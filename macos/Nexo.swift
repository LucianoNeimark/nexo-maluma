import SwiftUI
import AppKit

private let violet = Color(red: 0.38, green: 0.22, blue: 0.88)

@main
struct NexoNode: App {
    @StateObject private var session = Session()
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate

    var body: some Scene {
        Window("Nexo Nodo", id: "node") {
            NodeView(session: session)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    session.stop()
                }
                .onDisappear { session.stop() }
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
        .commands { CommandGroup(replacing: .newItem) {} }
    }
}

final class Delegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        signal(SIGPIPE, SIG_IGN)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

private struct NodeView: View {
    @ObservedObject var session: Session
    @State private var ip = ""
    @State private var key = ""
    @State private var shareLocation = false
    @State private var keepAwake = false
    @FocusState private var focused: Field?
    private enum Field { case address, secret }
    private var isActive: Bool { session.running }

    var body: some View {
        VStack(spacing: 0) {
            NetworkArt(connected: session.phase.connected)
                .padding(.top, 20)
                .accessibilityHidden(true)
            Text(isActive ? session.phase.title : "Conectá tu Mac")
                .font(.system(size: 26, weight: .bold)).tracking(-0.7)
                .padding(.bottom, 7)
            Text(isActive ? session.nodeName + "   ·   " + ip : "Sumate a un entrenamiento de Nexo por VPN.")
                .foregroundStyle(.secondary)
                .font(.system(size: 14))
            Group {
                if isActive {
                    status
                } else {
                    fields
                }
            }
            .frame(minHeight: 294)

            Button(action: toggle) {
                HStack(spacing: 8) {
                    Image(systemName: isActive ? "stop.circle" : "arrow.right.circle")
                    Text(isActive ? "Desconectar" : "Conectar nodo")
                }.font(.system(size: 15, weight: .semibold))
                    .frame(maxWidth: .infinity, minHeight: 43)
                    .foregroundStyle(.white)
                    .background(isActive ? Color(red: 0.26, green: 0.24, blue: 0.38) : violet,
                                in: RoundedRectangle(cornerRadius: 11))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .keyboardShortcut(.defaultAction)
            .disabled(!isActive && (key.isEmpty || ip.isEmpty))
            .opacity(!isActive && (key.isEmpty || ip.isEmpty) ? 0.67 : 1)

            Label(isActive ? "El entrenamiento se detiene al cerrar la app." : "La clave solo se usa en esta sesión.",
                  systemImage: isActive ? "power" : "lock.shield")
                .font(.system(size: 12))
                .foregroundStyle(.secondary)
                .padding(.top, 18)
        }
        .padding(.horizontal, 36)
        .padding(.bottom, 26)
        .frame(width: 450)
        .background {
            LinearGradient(colors: [violet.opacity(0.10), .clear], startPoint: .top, endPoint: .center)
                .background(Color(nsColor: .windowBackgroundColor))
                .ignoresSafeArea()
        }
        .tint(violet)
        .onAppear { focused = .address }
        .onChange(of: session.running) { _, running in
            if !running { focused = .secret }
        }
    }

    private var fields: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 6) {
                Text("IP del coordinador").fontWeight(.medium)
                HStack {
                    Image(systemName: "network").frame(width: 20).foregroundStyle(.secondary)
                    TextField("100.90.0.1", text: $ip)
                        .accessibilityLabel("IP del coordinador")
                        .focused($focused, equals: .address)
                        .onSubmit { focused = .secret }
                }.modifier(InputStyle(selected: focused == .address))
            }

            VStack(alignment: .leading, spacing: 6) {
                Text("Clave de sesión").fontWeight(.medium)
                HStack {
                    Image(systemName: "key").frame(width: 20).foregroundStyle(.secondary)
                    SecureField("Pegá la clave del coordinador", text: $key)
                        .accessibilityLabel("Clave de sesión")
                        .focused($focused, equals: .secret)
                        .onSubmit { if !isActive && !ip.isEmpty && !key.isEmpty { toggle() } }
                }.modifier(InputStyle(selected: focused == .secret))
            }
            VStack(alignment: .leading, spacing: 5) {
                Toggle("Compartir mi zona en esta conexión", isOn: $shareLocation)
                    .toggleStyle(.switch)
                    .fontWeight(.medium)
                Text("Si activás esta opción, el coordinador verá la ciudad de referencia de tu huso horario. Con permiso de macOS, se actualizará una vez a tu zona redondeada a 0,1°.")
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            PowerToggle(enabled: $keepAwake)
            if session.phase == .error {
                Text(session.message)
                    .foregroundStyle(.red).font(.system(size: 12)).lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityLabel("Error. " + session.message)
            } else {
                Text("Conectate a la misma VPN antes de continuar.")
                    .font(.system(size: 12)).foregroundStyle(.secondary)
            }
        }
    }

    private var status: some View {
        VStack(spacing: 12) {
            if session.phase == .paused {
                Image(systemName: "pause.circle").font(.system(size: 32))
            } else if session.phase == .ready || session.phase == .sent {
                Image(systemName: "checkmark.circle.fill").font(.system(size: 32)).foregroundStyle(.green)
            } else {
                ProgressView().controlSize(.regular)
            }
            Text(session.message)
                .font(.system(size: 14, weight: .medium))
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            Text("Qwen2.5 0.5B   ·   LoRA   ·   MLX")
                .font(.system(size: 12)).foregroundStyle(.secondary)
        }
        .padding(20).frame(maxWidth: .infinity, minHeight: 142)
        .background(.background.opacity(0.7), in: RoundedRectangle(cornerRadius: 15))
    }

    private func toggle() {
        if isActive {
            session.stop()
        } else {
            ip = ip.trimmingCharacters(in: .whitespacesAndNewlines)
            session.start(ip: ip, token: key, shareLocation: shareLocation, keepAwake: keepAwake)
            keepAwake = false
            shareLocation = false
            key = ""
        }
    }
}

private struct InputStyle: ViewModifier {
    let selected: Bool

    func body(content: Content) -> some View {
        content.textFieldStyle(.plain).font(.system(size: 14))
            .padding(.horizontal, 12)
            .frame(height: 40)
            .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 9))
            .overlay(RoundedRectangle(cornerRadius: 9).stroke(selected ? violet : .secondary.opacity(0.3),
                                                                lineWidth: selected ? 1.7 : 1))
    }
}

private struct NetworkArt: View {
    let connected: Bool

    var body: some View {
        ZStack {
            ForEach([104.0, 140.0, 180.0], id: \.self) { size in
                Circle().stroke(violet.opacity(0.09), lineWidth: 1).frame(width: size)
            }
            HStack(spacing: 0) {
                side("laptopcomputer")
                Path { p in
                    p.move(to: .init(x: 0, y: 2))
                    p.addLine(to: .init(x: 178, y: 2))
                }
                .stroke(violet.opacity(0.52), style: StrokeStyle(lineWidth: 2, dash: [4, 4]))
                .frame(width: 178, height: 4)
                side("server.rack")
            }
            Image(nsImage: NSApp.applicationIconImage)
                .resizable().frame(width: 88, height: 88)
                .offset(y: -1)
        }
        .frame(width: 280, height: 120)
        .mask(LinearGradient(colors: [.clear, .black, .black, .clear], startPoint: .top, endPoint: .bottom))
    }

    private func side(_ name: String) -> some View {
        Image(systemName: name).font(.system(size: 18, weight: .medium))
            .foregroundStyle(connected ? Color.green : Color.purple)
            .frame(width: 40, height: 40)
            .background(.background, in: Circle())
            .shadow(color: violet.opacity(0.12), radius: 5, y: 2)
    }
}
