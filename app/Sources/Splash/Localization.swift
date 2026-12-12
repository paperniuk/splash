import Foundation

/// Localizes a string that reaches the UI through a variable rather than a
/// `LocalizedStringKey` literal.
func L(_ key: String) -> String {
    Bundle.main.localizedString(forKey: key, value: key, table: nil)
}
