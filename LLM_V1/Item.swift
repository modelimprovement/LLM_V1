import Foundation
import SwiftData

@Model
final class Conversation {
    var title: String
    var createdAt: Date
    var lastModifiedAt: Date
    @Relationship(deleteRule: .cascade, inverse: \PersistedMessage.conversation)
    var messages: [PersistedMessage] = []

    init(title: String = "New Conversation") {
        self.title = title
        self.createdAt = .now
        self.lastModifiedAt = .now
    }

    var sortedMessages: [PersistedMessage] {
        messages.sorted { $0.orderIndex < $1.orderIndex }
    }
}

@Model
final class PersistedMessage {
    var conversation: Conversation?
    var roleRaw: String
    var text: String
    var orderIndex: Int
    var createdAt: Date

    var role: MessageRole {
        get { MessageRole(rawValue: roleRaw) ?? .user }
        set { roleRaw = newValue.rawValue }
    }

    init(role: MessageRole, text: String, orderIndex: Int, conversation: Conversation) {
        self.roleRaw = role.rawValue
        self.text = text
        self.orderIndex = orderIndex
        self.createdAt = .now
        self.conversation = conversation
    }
}

enum MessageRole: String {
    case user
    case assistant
}
