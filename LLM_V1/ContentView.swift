import SwiftUI
import SwiftData

struct ContentView: View {
    @Environment(\.modelContext) private var modelContext
    @Query(sort: \Conversation.lastModifiedAt, order: .reverse)
    private var conversations: [Conversation]
    @State private var navigationPath = NavigationPath()

    var body: some View {
        NavigationStack(path: $navigationPath) {
            List {
                ForEach(conversations) { conversation in
                    NavigationLink(value: conversation.persistentModelID) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(conversation.title)
                                .font(.headline)
                                .lineLimit(1)
                            Text(conversation.lastModifiedAt, style: .relative)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
                .onDelete(perform: deleteConversations)
            }
            .navigationDestination(for: PersistentIdentifier.self) { id in
                if let conversation = modelContext.model(for: id) as? Conversation {
                    ConversationView(conversation: conversation)
                }
            }
            .overlay {
                if conversations.isEmpty {
                    ContentUnavailableView(
                        "No Conversations",
                        systemImage: "bubble.left.and.bubble.right",
                        description: Text("Tap + to start a new conversation.")
                    )
                }
            }
            .navigationTitle("LLM Chat")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button {
                        let conversation = Conversation()
                        modelContext.insert(conversation)
                        try? modelContext.save()
                        navigationPath.append(conversation.persistentModelID)
                    } label: {
                        Image(systemName: "plus")
                    }
                }
            }
        }
    }

    private func deleteConversations(at offsets: IndexSet) {
        for index in offsets {
            modelContext.delete(conversations[index])
        }
        try? modelContext.save()
    }
}

#Preview {
    ContentView()
        .modelContainer(for: [Conversation.self, PersistedMessage.self], inMemory: true)
}
