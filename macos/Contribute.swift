import SwiftUI
import Observation

enum Invitation: String {
    case rounds, layers

    init?(_ code: String) {
        if code.wholeMatch(of: /nxw_[a-zA-Z0-9_-]{43}/) != nil {
            self = .rounds
        } else if code.wholeMatch(of: /nexo1\.[a-zA-Z0-9_-]{40}/) != nil {
            self = .layers
        } else {
            return nil
        }
    }

    var consent: String {
        switch self {
        case .rounds:
            "Tu Mac procesa ejemplos de práctica y envía los ajustes y las métricas a Nexo por HTTPS. No necesitás VPN."
        case .layers:
            "Con Tailscale, compartís la capacidad de tu Mac, un identificador de arranque y tensores con el equipo. Se abre un puerto temporal para intercambiar el ajuste."
        }
    }
}

@MainActor @Observable
final class Contribution {
    var running = false
    var stopping = false
    var status = ""
    var failed = false
    var receipts = 0
    var output: URL?
    @ObservationIgnored private var worker: Process?
    @ObservationIgnored private let power: PowerSession
    private(set) var paused = false

    init(power: PowerSession? = nil) {
        self.power = power ?? PowerSession()
    }

    func start(_ code: String, keepAwake: Bool = false) {
        guard !running, Invitation(code) != nil else { return }
        receipts = 0
        output = nil
        failed = false
        running = true
        power.start(enabled: keepAwake, launch: { [weak self] in
            self?.launch(code)
        }, pause: { [weak self] condition in
            guard let self else { return }
            self.paused = true
            self.status = condition.message + " Nexo reintenta tras un minuto estable."
            if let child = self.worker, child.isRunning { self.retire(child) }
        })
    }

    private func launch(_ code: String) {
        paused = false
        guard worker == nil else {
            // Never overlap a retiring worker with a second copy of the model.
            power.stop()
            failed = true
            status = "El aporte anterior sigue cerrándose. Desconectá y volvé a intentar."
            return
        }
        status = "Preparando el modelo…"
        let child = Process()
        let input = Pipe(), messages = Pipe()
        do {
            guard let lib = Bundle.main.resourceURL?.appending(path: "lib") else {
                throw CocoaError(.fileNoSuchFile)
            }
            let base = try FileManager.default.url(for: .applicationSupportDirectory,
                in: .userDomainMask, appropriateFor: nil, create: true)
            let directory = base.appending(path: "Nexo/runs/\(UUID().uuidString)", directoryHint: .isDirectory)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                     attributes: [.posixPermissions: 0o700])
            child.executableURL = lib.appending(path: "runtime/bin/python3.12")
            child.currentDirectoryURL = directory
            child.arguments = ["-I", "-B", "-u", "-c",
                "import sys; sys.path.insert(0,sys.argv[1]); from nexo.product.mac_join import run_native; raise SystemExit(run_native())",
                lib.path]
            child.environment = ["HOME": FileManager.default.homeDirectoryForCurrentUser.path,
                                 "PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin",
                                 "LANG": "en_US.UTF-8", "TMPDIR": FileManager.default.temporaryDirectory.path,
                                 "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"]
            child.standardInput = input
            child.standardOutput = messages
            child.standardError = FileHandle.nullDevice
            try child.run()
            worker = child
            Task {
                // Drain the pipe before interpreting exit so the last receipt is visible.
                do {
                    for try await line in messages.fileHandleForReading.bytes.lines {
                        guard worker === child else { return }
                        receive(line)
                    }
                } catch {
                    if child.isRunning { child.terminate() }
                }
                while child.isRunning { try? await Task.sleep(for: .milliseconds(60)) }
                guard worker === child else { return }
                finish(child.terminationStatus, in: directory)
            }
            try input.fileHandleForWriting.write(contentsOf: Data((code + "\n").utf8))
            try input.fileHandleForWriting.close()
        } catch {
            power.stop()
            try? input.fileHandleForWriting.close()
            if child.isRunning { child.terminate() }
            worker = nil
            running = false
            failed = true
            status = "No se pudo iniciar Nexo. Volvé a descargar el ZIP completo."
        }
    }

    private func receive(_ line: String) {
        guard !stopping, !paused else { return }
        // Translate known local events only. Never render raw worker output or paths.
        if line == "Nexo recibió tu aporte." {
            receipts += 1
            status = "Aporte confirmado. Esperando el próximo lote…"
        } else if line.hasPrefix("Tu Mac está conectada") || line.contains("conectado. Ctrl+C") {
            status = "Conectada. Esperando trabajo…"
        } else if line.hasPrefix("Procesando la capa") || line.hasPrefix("Procesando las capas") {
            status = String(line.prefix(60))
        } else if line.hasPrefix("Conectá Tailscale") {
            status = "Conectá Tailscale y revisá la invitación a la Mac coordinadora."
            failed = true
        } else if line.hasPrefix("Adaptador verificado") {
            status = "Ajuste recibido y verificado."
        } else if line.hasPrefix("Entrenamiento completo") {
            status = "Entrenamiento completo."
        } else if line.hasPrefix("El equipo detuvo") {
            status = "El equipo detuvo el entrenamiento."
            failed = true
        }
    }

    private func finish(_ result: Int32, in directory: URL) {
        worker = nil
        defer {
            if (try? FileManager.default.contentsOfDirectory(atPath: directory.path))?.isEmpty == true {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        guard !paused else { return }
        power.stop()
        running = false
        if stopping {
            status = "Desconectada."
            failed = false
        } else if result == 0 {
            status = "Entrenamiento completo."
            if FileManager.default.fileExists(atPath: directory.appending(path: "adapter.safetensors").path) {
                output = directory
            }
        } else if !failed {
            failed = true
            status = "Se cerró la sesión. Verificá el código y la conexión antes de volver a intentar."
        }
        stopping = false
    }

    func stop() {
        power.stop()
        paused = false
        guard let child = worker else {
            running = false
            status = "Desconectada."
            return
        }
        stopping = true
        guard child.isRunning else { return }
        status = "Desconectando…"
        retire(child)
    }

    // Give Swarm a chance to close its connection before the coordinator times out.
    private func retire(_ child: Process) {
        child.interrupt()
        Task {
            try? await Task.sleep(for: .seconds(3))
            if worker === child && child.isRunning { child.terminate() }
        }
    }

    func terminate() {
        power.stop()
        paused = false
        running = false
        if let child = worker, child.isRunning { child.terminate() }
        worker = nil
    }
}

struct ContributionView: View {
    @State private var session = Contribution()
    @State private var code = ""
    @State private var keepAwake = false
    private var clean: String { code.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 9) {
                Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 32, height: 32)
                Text("Nexo").font(.title2.bold())
                Spacer()
                Link("Guía ↗", destination: URL(string: "https://nexo-rondas.vercel.app/unirse/")!)
            }
            Text(session.running ? "Tu Mac en el equipo" : "Sumá tu Mac")
                .font(.system(size: 29, weight: .semibold))
            if !session.running {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Código de invitación").font(.headline)
                    SecureField("Pegá el código privado", text: $code)
                        .textContentType(.password).textFieldStyle(.roundedBorder).controlSize(.large)
                        .accessibilityLabel("Código de invitación")
                    Text(Invitation(clean)?.consent ?? (clean.isEmpty
                         ? "Pedíselo a quien coordina. Aportá solo a equipos de confianza."
                         : "El código completo empieza con nxw_ o nexo1."))
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
            }
            if !session.running { PowerToggle(enabled: $keepAwake) }
            if !session.status.isEmpty {
                HStack(alignment: .center, spacing: 10) {
                    if session.paused {
                        Image(systemName: "pause.circle")
                    } else if session.running {
                        ProgressView().controlSize(.small)
                    }
                    Text(session.status).foregroundStyle(session.failed ? Color.red : Color.primary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            if session.receipts > 0 {
                Text("Aportes confirmados · \(session.receipts)").monospacedDigit()
            }
            if let url = session.output {
                Button("Ver ajuste en Finder") { NSWorkspace.shared.open(url) }
            }
            if session.running {
                Button("Desconectar", role: .destructive) { session.stop() }
                    .disabled(session.stopping).controlSize(.large)
            } else {
                Button {
                    session.start(clean, keepAwake: keepAwake)
                    keepAwake = false
                    code = ""
                } label: {
                    Text("Aportar").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(Invitation(clean) == nil)
            }
        }
        .padding(28)
        .frame(width: 438)
        .onDisappear { session.terminate() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
            session.terminate()
        }
    }
}

@main
struct NexoContributor: App {
    var body: some Scene {
        Window("Nexo", id: "nexo") {
            ContributionView()
        }
        .windowResizability(.contentSize)
        .windowStyle(.hiddenTitleBar)
    }
}
