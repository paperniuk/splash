import Foundation
import IOKit
import SwiftUI

/// The whole GPU's power ceiling, the AGXAccelerator property splash-m1's own power
/// tooling uses: milliwatts on AbsoluteTarget, -1000 to remove the cap.
final class GPUPowerCap: @unchecked Sendable {
    static let shared = GPUPowerCap()

    private var service: io_service_t = 0
    private(set) var applied = false
    private(set) var appliedMilliwatts: Int64?

    private init() {
        guard let matching = "AGXAccelerator".withCString({ IOServiceMatching($0) }) else { return }
        service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
    }

    var supported: Bool { service != 0 }

    func readMilliwatts() -> Int64? {
        guard service != 0 else { return nil }
        let key = "MaxGPUAbsolutePower" as CFString
        guard let value = IORegistryEntryCreateCFProperty(
            service, key, kCFAllocatorDefault, 0
        )?.takeRetainedValue() else { return nil }
        return (value as? NSNumber)?.int64Value
    }

    @discardableResult
    func setMilliwatts(_ milliwatts: Int64) -> Bool {
        guard service != 0 else { return false }
        let properties: [String: Any] = [
            "SetMaxGPUAbsolutePower": kCFBooleanTrue as Any,
            "AbsoluteTarget": NSNumber(value: milliwatts),
        ]
        let result = IORegistryEntrySetCFProperties(service, properties as CFDictionary)
        if result == KERN_SUCCESS {
            applied = milliwatts > 0
            appliedMilliwatts = milliwatts > 0 ? milliwatts : nil
        }
        return result == KERN_SUCCESS
    }

    @discardableResult
    func apply(watts: Int) -> Bool { setMilliwatts(Int64(watts) * 1000) }

    func clearIfApplied() {
        if applied { _ = setMilliwatts(-1000) }
    }
}

/// The launch options' power row: a whole-GPU ceiling while this app's server runs.
struct GPUPowerRow: View {
    @AppStorage("gpuPowerEnabled") private var enabled = true
    @AppStorage("gpuPowerWatts") private var watts = 40

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(L("GPU 功耗上限"))
                Spacer()
                Text("\(watts) W").monospacedDigit().foregroundStyle(.secondary)
                Toggle("", isOn: $enabled)
                    .labelsHidden()
                    .toggleStyle(.switch)
                    .controlSize(.mini)
            }
            Slider(value: Binding(
                get: { Double(watts) },
                set: { watts = Int($0.rounded()) }
            ), in: 20...80, step: 1)
            .disabled(!enabled)
            Text(L("只在 Splash 服务器运行时应用，停止后恢复系统上限。"))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(.vertical, 6)
        .onChange(of: watts) { _, _ in applySoon() }
        .onChange(of: enabled) { _, _ in applySoon() }
    }

    private func applySoon() {
        NotificationCenter.default.post(name: .gpuPowerChanged, object: nil)
    }
}

extension Notification.Name {
    static let gpuPowerChanged = Notification.Name("gpuPowerChanged")
}
