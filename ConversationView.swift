import SwiftUI
import SwiftData
import MLXLLM
import MLXLMCommon
import HuggingFace
import Tokenizers

private struct HubBridge: MLXLMCommon.Downloader {
    private let upstream: HuggingFace.HubClient

    init(_ upstream: HuggingFace.HubClient = HubClient()) {
        self.upstream = upstream
    }

    func download(
        id: String,
        revision: String?,
        matching patterns: [String],
        useLatest: Bool,
        progressHandler: @Sendable @escaping (Foundation.Progress) -> Void
    ) async throws -> URL {
        guard let repoID = HuggingFace.Repo.ID(rawValue: id) else {
            throw HuggingFaceDownloaderError.invalidRepositoryID(id)
        }
        let revision = revision ?? "main"
        return try await upstream.downloadSnapshot(
            of: repoID,
            revision: revision,
            matching: patterns,
            progressHandler: { @MainActor progress in
                progressHandler(progress)
            }
        )
    }
}

private struct TokenizerBridge: MLXLMCommon.Tokenizer {
    private let upstream: any Tokenizers.Tokenizer

    init(_ upstream: any Tokenizers.Tokenizer) {
        self.upstream = upstream
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            return try upstream.applyChatTemplate(
                messages: messages, tools: tools, additionalContext: additionalContext)
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

private struct TransformersLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        let upstream = try await Tokenizers.AutoTokenizer.from(modelFolder: directory)
        return TokenizerBridge(upstream)
    }
}

private enum HuggingFaceDownloaderError: LocalizedError {
    case invalidRepositoryID(String)

    var errorDescription: String? {
        switch self {
        case .invalidRepositoryID(let id):
            return "Invalid Hugging Face repository ID: '\(id)'. Expected format 'namespace/name'."
        }
    }
}

// MARK: - Shared Model Manager

@MainActor
@Observable
class ModelManager {
    static let shared = ModelManager()

    var isLoading = false
    var downloadProgress = 0.0
    var errorMessage: String?
    var isLoaded: Bool { container != nil }

    private(set) var container: MLXLMCommon.ModelContainer?

    private init() {}

    func load() async {
        guard container == nil, !isLoading else { return }
        isLoading = true
        errorMessage = nil

        do {
            let configuration = ModelConfiguration(
                id: "mlx-community/Qwen3-4B-4bit"
            )

            let loaded = try await LLMModelFactory.shared.loadContainer(
                from: HubBridge(),
                using: TransformersLoader(),
                configuration: configuration,
                progressHandler: { progress in
                    Task { @MainActor in
                        self.downloadProgress = progress.fractionCompleted
                    }
                }
            )
            self.container = loaded
        } catch {
            errorMessage = "Failed to load model: \(error.localizedDescription)"
        }

        isLoading = false
    }
}

// MARK: - Chat Message (UI)

struct ChatMessage: Identifiable {
    let id: UUID
    let role: MessageRole
    var text: String

    init(id: UUID = UUID(), role: MessageRole, text: String) {
        self.id = id
        self.role = role
        self.text = text
    }
}

// MARK: - Conversation View Model

@MainActor
@Observable
class ConversationViewModel {
    var messages: [ChatMessage] = []
    var inputText = ""
    var isGenerating = false
    var errorMessage: String?

    private var chatSession: ChatSession?
    private var generationTask: Task<Void, Never>?
    private var pendingUserMessage: PersistedMessage?
    private var titleBeforeSend: String?
    private let conversation: Conversation
    private let modelContext: SwiftData.ModelContext

    init(conversation: Conversation, modelContext: SwiftData.ModelContext) {
        self.conversation = conversation
        self.modelContext = modelContext
    }

    func loadHistory() {
        let persisted = conversation.sortedMessages
        messages = persisted.map { ChatMessage(role: $0.role, text: $0.text) }
    }

    func initializeSession() {
        guard let container = ModelManager.shared.container else { return }

        if messages.isEmpty {
            chatSession = ChatSession(container)
        } else {
            let history: [Chat.Message] = messages.map { msg in
                switch msg.role {
                case .user: Chat.Message.user(msg.text)
                case .assistant: Chat.Message.assistant(msg.text)
                }
            }
            chatSession = ChatSession(container, history: history)
        }
    }

    func cancel() {
        generationTask?.cancel()
        generationTask = nil

        guard isGenerating else { return }

        if let pendingUserMessage {
            modelContext.delete(pendingUserMessage)
        }
        if let last = messages.last, last.role == .assistant, last.text.isEmpty {
            messages.removeLast()
        }
        if let last = messages.last, last.role == .user {
            messages.removeLast()
        }
        if let titleBeforeSend {
            conversation.title = titleBeforeSend
        }
        try? modelContext.save()

        pendingUserMessage = nil
        titleBeforeSend = nil
        isGenerating = false

        initializeSession()
    }

    func send() {
        let prompt = inputText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isGenerating, chatSession != nil else { return }

        inputText = ""

        let userMessage = ChatMessage(role: .user, text: prompt)
        messages.append(userMessage)
        pendingUserMessage = persistMessage(role: .user, text: prompt)

        let assistantMessage = ChatMessage(role: .assistant, text: "")
        messages.append(assistantMessage)
        isGenerating = true
        errorMessage = nil

        if messages.count == 2 {
            titleBeforeSend = conversation.title
            conversation.title = String(prompt.prefix(50))
        }

        generationTask = Task {
            do {
                for try await chunk in chatSession!.streamResponse(to: prompt) {
                    if Task.isCancelled { break }
                    messages[messages.count - 1].text += chunk
                }
                if !Task.isCancelled {
                    _ = persistMessage(role: .assistant, text: messages[messages.count - 1].text)
                }
            } catch {
                if !Task.isCancelled {
                    errorMessage = error.localizedDescription
                    if messages.last?.text.isEmpty == true {
                        messages.removeLast()
                    }
                }
            }
            if !Task.isCancelled {
                conversation.lastModifiedAt = .now
                try? modelContext.save()
                pendingUserMessage = nil
                titleBeforeSend = nil
                isGenerating = false
            }
            generationTask = nil
        }
    }

    @discardableResult
    private func persistMessage(role: MessageRole, text: String) -> PersistedMessage {
        let message = PersistedMessage(
            role: role,
            text: text,
            orderIndex: conversation.messages.count,
            conversation: conversation
        )
        modelContext.insert(message)
        try? modelContext.save()
        return message
    }
}

// MARK: - Conversation View

struct ConversationView: View {
    @Environment(\.modelContext) private var modelContext
    var conversation: Conversation

    @State private var viewModel: ConversationViewModel?
    @State private var modelManager = ModelManager.shared

    var body: some View {
        Group {
            if let viewModel {
                if modelManager.isLoaded {
                    chatView(viewModel)
                } else {
                    modelLoadingView
                }
            } else {
                ProgressView()
            }
        }
        .navigationTitle(conversation.title)
        .navigationBarTitleDisplayMode(.inline)
        .task {
            let vm = ConversationViewModel(conversation: conversation, modelContext: modelContext)
            vm.loadHistory()
            viewModel = vm

            await modelManager.load()
            vm.initializeSession()
        }
        .onDisappear {
            viewModel?.cancel()
        }
    }

    private var modelLoadingView: some View {
        VStack(spacing: 20) {
            if modelManager.isLoading {
                VStack(spacing: 12) {
                    ProgressView(value: modelManager.downloadProgress) {
                        Text("Loading Qwen3 model...")
                            .font(.headline)
                    } currentValueLabel: {
                        Text("\(Int(modelManager.downloadProgress * 100))%")
                            .monospacedDigit()
                    }
                    .padding(.horizontal, 40)

                    Text("This may take a while on first launch.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            } else if let error = modelManager.errorMessage {
                ContentUnavailableView {
                    Label("Model Load Failed", systemImage: "exclamationmark.triangle")
                } description: {
                    Text(error)
                } actions: {
                    Button("Retry") {
                        Task {
                            await modelManager.load()
                            viewModel?.initializeSession()
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }
            }
        }
    }

    private func chatView(_ viewModel: ConversationViewModel) -> some View {
        VStack(spacing: 0) {
            if viewModel.messages.isEmpty {
                ContentUnavailableView(
                    "Start a Conversation",
                    systemImage: "bubble.left.and.bubble.right",
                    description: Text("Type a message below to begin.")
                )
                .frame(maxHeight: .infinity)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 12) {
                            ForEach(viewModel.messages) { message in
                                MessageBubble(message: message)
                                    .id(message.id)
                            }
                        }
                        .padding()
                    }
                    .onChange(of: viewModel.messages.last?.text) {
                        if let lastID = viewModel.messages.last?.id {
                            withAnimation {
                                proxy.scrollTo(lastID, anchor: .bottom)
                            }
                        }
                    }
                }
            }

            if let error = viewModel.errorMessage {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .padding(.horizontal)
            }

            Divider()
            inputBar(viewModel)
        }
    }

    private func inputBar(_ viewModel: ConversationViewModel) -> some View {
        HStack(spacing: 12) {
            TextField("Message...", text: Bindable(viewModel).inputText, axis: .vertical)
                .textFieldStyle(.plain)
                .lineLimit(1...5)
                .onSubmit {
                    viewModel.send()
                }

            Button {
                viewModel.send()
            } label: {
                Image(systemName: viewModel.isGenerating ? "stop.circle.fill" : "arrow.up.circle.fill")
                    .font(.title2)
                    .symbolRenderingMode(.hierarchical)
            }
            .disabled(viewModel.inputText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && !viewModel.isGenerating)
        }
        .padding(.horizontal)
        .padding(.vertical, 8)
    }
}

// MARK: - Message Bubble

struct MessageBubble: View {
    let message: ChatMessage

    var body: some View {
        HStack {
            if message.role == .user { Spacer(minLength: 60) }

            Text(message.text.isEmpty ? "..." : message.text)
                .padding(12)
                .background(message.role == .user ? Color.blue : Color(.systemGray5))
                .foregroundStyle(message.role == .user ? .white : .primary)
                .clipShape(RoundedRectangle(cornerRadius: 16))

            if message.role == .assistant { Spacer(minLength: 60) }
        }
    }
}

#Preview {
    NavigationStack {
        ConversationView(conversation: Conversation(title: "Preview"))
    }
    .modelContainer(for: [Conversation.self, PersistedMessage.self], inMemory: true)
}
