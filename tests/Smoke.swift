// Launch exactly the Session used by SwiftUI, outside the GUI, from an extracted ZIP.
import Foundation

@main
struct Smoke {
    @MainActor static func main() async throws {
        let resources = URL(fileURLWithPath: CommandLine.arguments[1])
        let endpoint = CommandLine.arguments[2]
        let credential = readLine()!
        let a = Session(resources: resources)
        let b = Session(resources: resources)
        defer { a.stop(); b.stop() }
        let timeout = Date().addingTimeInterval(90)
        a.start(ip: endpoint, token: "invalid-demo-token")
        while a.running && Date() < timeout { try await Task.sleep(for: .milliseconds(100)) }
        guard a.phase == .error, a.message.contains("Clave rechazada") else {
            print(a.phase, a.message)
            throw TestError.expectedRejection
        }
        print("Autenticación inválida rechazada")
        a.start(ip: endpoint, token: credential)
        b.start(ip: endpoint, token: credential)
        var last = ""
        while Date() < timeout {
            let state = "\(a.phase) \(a.message) | \(b.phase) \(b.message)"
            if state != last { print(state); last = state }
            guard a.running && b.running else { throw TestError.unexpectedExit }
            if [a, b].allSatisfy({ $0.phase == .sent && $0.message.contains("Ronda 2") }) {
                print("Dos nodos completaron dos rondas con el modelo empaquetado.")
                return
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw TestError.timeout
    }
    enum TestError: Error { case expectedRejection, unexpectedExit, timeout }
}
