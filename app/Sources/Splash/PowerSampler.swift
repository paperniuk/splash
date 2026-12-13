import Foundation
import SwiftUI

/// The GPU's power, read from macmon's sudoless IOReport samples once a second.
@MainActor
final class PowerSampler: ObservableObject {
    static let shared = PowerSampler()

    /// The GPU's power in watts, nil until the first sample and while macmon is unavailable.
    @Published private(set) var gpuWatts: Double?

    private var macmon: Process?
    private var tail = Data()
    private let decoder = JSONDecoder()

    private struct Sample: Decodable {
        let gpuPower: Double?

        enum CodingKeys: String, CodingKey {
            case gpuPower = "gpu_power"
        }
    }

    func start() {
        guard macmon == nil, let path = Self.macmonPath() else { return }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = ["pipe", "-i", "1000"]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            Task { @MainActor in self?.consume(data) }
        }
        process.terminationHandler = { [weak self] _ in
            Task { @MainActor in
                self?.macmon = nil
                self?.gpuWatts = nil
            }
        }
        do {
            try process.run()
            macmon = process
        } catch {
            macmon = nil
        }
    }

    func stop() {
        macmon?.terminate()
        macmon = nil
        gpuWatts = nil
    }

    private func consume(_ data: Data) {
        tail.append(data)
        while let newline = tail.firstIndex(of: 0x0A) {
            let line = tail[..<newline]
            tail = tail[tail.index(after: newline)...]
            if let sample = try? decoder.decode(Sample.self, from: line) {
                gpuWatts = sample.gpuPower
            }
        }
    }

    /// macmon, from Homebrew or beside the app; nil where it is not installed.
    private static func macmonPath() -> String? {
        var paths = ["/opt/homebrew/bin/macmon", "/usr/local/bin/macmon"]
        if let resources = Bundle.main.resourceURL {
            paths.insert(resources.appendingPathComponent("macmon").path, at: 0)
        }
        return paths.first { FileManager.default.isExecutableFile(atPath: $0) }
    }
}
