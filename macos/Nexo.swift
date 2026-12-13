import SwiftUI
import AppKit
import WebKit

private let ink = Color(red: 0.06, green: 0.17, blue: 0.18)
private let muted = Color(red: 0.32, green: 0.40, blue: 0.42)
private let green = Color(red: 0.01, green: 0.43, blue: 0.33)
private let mint = Color(red: 0.56, green: 0.95, blue: 0.78)
private let line = Color(red: 0.86, green: 0.90, blue: 0.89)
private let paper = Color(red: 0.96, green: 0.97, blue: 0.97)
private let accents = [Color(red: 0.05, green: 0.58, blue: 0.45),
                       Color(red: 0.82, green: 0.53, blue: 0.12),
                       Color(red: 0.39, green: 0.38, blue: 0.80)]

private func decimal(_ value: Double, _ places: Int = 1) -> String {
    String(format: "%.*f", places, value).replacingOccurrences(of: ".", with: ",")
}

@main
struct NexoNode: App {
    @StateObject private var session = Session()
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate

    var body: some Scene {
        Window("Nexo Nodo", id: "node") {
            NodeView(session: session)
                .preferredColorScheme(.light)
                .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                    session.stop()
                }
                .onDisappear { session.stop() }
        }
        .windowStyle(.hiddenTitleBar)
        .defaultSize(width: 998, height: 696)
        .windowResizability(.contentMinSize)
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
    @State private var mode = DisplayMode.record
    @State private var connecting = false
    @State private var ip = ""
    @State private var preview = NetworkPreview()
    @State private var selected = 0
    @State private var clock = Date()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    private let timer = Timer.publish(every: 0.5, on: .main, in: .common).autoconnect()

    private var past: Bool { mode == .record }
    private var demo: Bool { mode == .demo }
    private var stale: Bool {
        session.snapshotAt.map { clock.timeIntervalSince($0) > 6 } ?? false
    }
    private var nodes: [Contribution] {
        if past { return Contribution.previous }
        if demo { return preview.nodes }
        return session.snapshot?.nodes.map(Contribution.init) ?? []
    }
    private var count: Int { nodes.filter(\.online).count }
    private var own: Contribution? { nodes.first(where: \.mine) }
    private var total: Int { nodes.reduce(0) { $0 + $1.work } }
    private var chosen: Contribution? { nodes.first { $0.id == selected } ?? own ?? nodes.first }
    private var highlight: Int { chosen?.id ?? 0 }
    private var statusLine: String {
        if past { return "Registro histórico   /   Qwen2.5 14B   /   Datos ficticios" }
        if demo { return "Simulación local   /   Aportes ficticios   /   Sin conexión a otras Mac" }
        guard session.running else { return "Sin sesión   /   Tu Mac no está aportando cómputo" }
        if stale { return "Última lectura hace \(max(0, Int(clock.timeIntervalSince(session.snapshotAt ?? clock)))) s   /   Esperando datos" }
        if let s = session.snapshot {
            let phase = ["training":"Entrenando", "evaluating":"Evaluando", "completed":"Finalizado",
                         "stopped":"Detenido", "failed":"Interrumpido", "idle":"En espera"][s.phase] ?? ""
            return "Qwen2.5 0,5B   /   \(phase)   /   Ronda \(s.round) de \(s.rounds)"
        }
        return session.phase.title
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            if mode == .lab {
                LabPage().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                VStack(alignment: .leading, spacing: 11) {
                    heading
                    hero
                    if mode == .live && nodes.isEmpty { waiting } else { roster }
                    footer
                }.padding(.horizontal, 24).padding(.vertical, 15)
            }
        }
        .font(.system(size: 13)).foregroundStyle(ink)
        .background(paper.ignoresSafeArea()).tint(green)
        .frame(minWidth: 860, minHeight: 612)
        .sheet(isPresented: $connecting) {
            ConnectionView(session: session, address: $ip) { mode = .live; connecting = false }
        }
        .onChange(of: mode) { _, _ in selected = 0 }
        .onReceive(timer) { time in
            if mode == .demo && scenePhase == .active && !connecting { preview.step() }
            if mode == .live { clock = time }
        }
    }

    private var header: some View {
        HStack(spacing: 15) {
            HStack(spacing: 6) {
                Image(nsImage:NSApp.applicationIconImage).resizable().frame(width: 34, height: 34)
                Text("Nexo Nodo").font(.system(size: 20, weight: .bold)).tracking(-0.9)
            }
            Spacer()
            HStack(spacing: 4) {
                ForEach(DisplayMode.allCases, id: \.self) { view in
                    Button {
                        mode = view
                    } label: {
                        Text(view.rawValue).font(.system(size: 13, weight: .semibold))
                            .padding(.horizontal, 11).frame(height: 32)
                            .foregroundStyle(mode == view ? green : muted)
                            .background(mode == view ? green.opacity(0.10) : Color.clear,
                                        in: RoundedRectangle(cornerRadius: 8))
                            .contentShape(Rectangle())
                    }.buttonStyle(.plain).accessibilityAddTraits(mode == view ? .isSelected : [])
                }
            }
            Spacer()
            Button {
                if session.running { session.stop(); mode = .live }
                else { connecting = true }
            } label: {
                Label(session.running ? "Desconectar" : "Conectar Mac",
                      systemImage: session.running ? "power" : "plus")
                    .font(.system(size: 13, weight: .semibold)).foregroundStyle(.white)
                    .padding(.horizontal, 14).frame(height: 34)
                    .background(session.running ? ink : green, in: RoundedRectangle(cornerRadius: 9))
                    .contentShape(Rectangle())
            }.buttonStyle(.plain).keyboardShortcut("k", modifiers: [.command])
        }
        .padding(.horizontal,24).padding(.top, 7).padding(.bottom, 13)
        .background(Color.white.ignoresSafeArea(edges: .top))
        .overlay(alignment:.bottom) { Divider() }
    }

    private var heading: some View {
        HStack(spacing: 10) {
            VStack(alignment:.leading,spacing:5) {
                Text(past ? "Un modelo, tres Mac" : demo ? "Red simulada" : "Cómputo compartido")
                    .font(.system(size: 28, weight: .bold)).tracking(-1.0)
                Text(statusLine).font(.system(size: 12, weight: .medium)).foregroundStyle(muted)
            }
            Spacer()
            if demo {
                Picker("Cantidad",selection: Binding(get:{preview.target}, set:{ target in
                    preview = NetworkPreview(target: target); selected = 0
                })) {
                    ForEach([3, 8, 12, 24, 48, 64],id:\.self) { Text("\($0) nodos").tag($0) }
                }.labelsHidden().frame(width:115)
                Button(preview.paused ? "Reanudar" : "Pausar") { preview.paused.toggle() }
                Button { preview = NetworkPreview(target: preview.target); selected=0 }
                    label: {Image(systemName:"arrow.counterclockwise")}.help("Repetir simulación")
            } else {
                Label(past ? "Prueba terminada" : session.running ? session.phase.title : "Sin conexión",
                      systemImage: past ? "checkmark.seal.fill" : session.phase.connected ? "wifi" : "wifi.slash")
                    .font(.system(size: 12, weight: .semibold)).foregroundStyle(past || session.phase.connected ? green : muted)
                    .padding(.horizontal,12).padding(.vertical,8).background(Color.white,in:Capsule())
            }
        }
    }
    private var hero: some View {
        HStack(spacing: 8) {
            VStack(alignment: .leading, spacing: 12) {
                Text(past ? "QWEN2.5 14B  /  BF16" : demo ? "ESCENARIO DE \(preview.target) NODOS" : "SESIÓN DE CLASIFICACIÓN")
                    .font(.system(size: 11, weight:.semibold, design:.monospaced)).tracking(1.1).foregroundStyle(mint)
                HStack(alignment:.firstTextBaseline,spacing:10) {
                    Text(mode == .live && (stale || session.running && nodes.isEmpty) ? "—" : "\(count)")
                        .font(.system(size: 52,weight:.bold)).tracking(-2.2).foregroundStyle(mint)
                    Text(past ? "Mac participaron" : count == 1 ? "nodo conectado" : "nodos conectados")
                        .font(.system(size: 21, weight:.semibold)).tracking(-0.55)
                }.lineLimit(1).minimumScaleFactor(0.85)
                HStack(spacing:26) {
                    metric(past ? "Capas" : "Ejemplos", past ? "48 / 48" : "\(total)")
                    metric(past ? "Pesos" : "Tiempo sumado", past ? "27,51 GiB" : decimal(nodes.reduce(0) { $0+$1.seconds })+" s")
                    metric(past ? "Duración" : "Tu aporte", past ? "7 min 32 s" : share(own?.work ?? 0))
                }
            }.frame(minWidth:340, alignment:.leading)
            Spacer(minLength:4)
            NetworkPlot(nodes:nodes, selected:highlight, past:past,
                        moving: !reduceMotion && (demo ? !preview.paused : mode == .live && !stale && session.phase.connected),
                        action:{selected=$0})
                .frame(maxWidth:460,maxHeight:.infinity)
        }.padding(.leading,26).padding(.trailing,14).padding(.vertical,12)
        .frame(maxWidth:.infinity).frame(height:174)
        .foregroundStyle(.white)
        .background(LinearGradient(colors:[ink,Color(red:0.06,green:0.235,blue:0.23)],
                                   startPoint:.leading,endPoint:.trailing),in:RoundedRectangle(cornerRadius:18))
    }

    private func metric(_ caption: String, _ value: String) -> some View {
        VStack(alignment:.leading,spacing:4) {
            Text(caption).font(.system(size:12,weight:.medium)).foregroundStyle(Color.white.opacity(0.72))
            Text(value).font(.system(size:18,weight:.semibold)).monospacedDigit().tracking(-0.5)
        }.lineLimit(1).minimumScaleFactor(0.75)
    }
    private func share(_ value: Int) -> String {
        total > 0 ? decimal(Double(value) * 100 / Double(total))+" %" : "—"
    }
    private var waiting: some View {
        VStack(spacing:13) {
            if session.phase == .paused { Image(systemName: "pause.circle").font(.largeTitle) }
            else if session.running && !session.phase.connected { ProgressView().controlSize(.small) }
            Text(session.running ? session.phase.title : session.phase == .error ? "Revisá la conexión" : "Conectá esta Mac al equipo")
                .font(.system(size:20,weight:.semibold))
            Text(session.message.isEmpty ? "Necesitás la IP privada y la clave del coordinador de Nexo." : session.message)
                .foregroundStyle(session.phase == .error ? Color.red : muted)
                .multilineTextAlignment(.center).frame(maxWidth:580)
            if !session.running {
                Button("Ingresar IP y clave"){ connecting = true }.controlSize(.large).buttonStyle(.borderedProminent)
            } else if session.phase.connected {
                Text("Sin información del resto de la red. Verificá la versión del coordinador.")
                    .foregroundStyle(muted)
            }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
            .background(Color.white,in:RoundedRectangle(cornerRadius:15))
    }

    private var roster: some View {
        VStack(spacing:0) {
            HStack {
                Text(past ? "Reparto de las 48 capas" : "Aporte por nodo")
                    .font(.system(size: 17,weight:.semibold)).tracking(-0.4)
                Spacer()
                if demo, let node = chosen {
                    Text(node.title).fontWeight(.medium).foregroundStyle(muted)
                    Button(node.online ? "Simular salida" : "Simular regreso") { preview.flip(node.id) }
                } else {
                    Text(past ? "24 pasos completados" : "Ejemplos aceptados en esta ronda")
                        .font(.system(size:12)).foregroundStyle(muted)
                }
            }.frame(height:42).padding(.horizontal,18)
            HStack(spacing:12) {
                col(past ? "Equipo" : "Nodo",146)
                col(past ? "Tramo" : "Estado",102)
                Text(past ? "Porcentaje de capas" : "Parte de la ronda").frame(maxWidth:.infinity,alignment:.leading)
                col(past ? "N.º de capas" : "Ejemplos",75,.trailing)
                col(past ? "Pesos" : "Cómputo",90,.trailing)
                col(past ? "Pico MLX" : "Ejemplos/s",86,.trailing)
            }.font(.system(size:12,weight:.medium)).foregroundStyle(muted)
                .padding(.horizontal,18).frame(height:30).background(paper.opacity(0.9))
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing:0) {
                        ForEach(nodes) { item in
                            row(item).id(item.id)
                        }
                    }
                }
                .onChange(of:highlight) { _, id in
                    if id>0 { proxy.scrollTo(id,anchor:.center) }
                }
            }
        }.frame(maxWidth:.infinity,maxHeight:.infinity)
            .background(Color.white).clipShape(RoundedRectangle(cornerRadius:15))
            .overlay(RoundedRectangle(cornerRadius:15).stroke(line,lineWidth:1))
    }
    private func col(_ name:String, _ width:CGFloat, _ anchor:Alignment = .leading) -> some View {
        Text(name).lineLimit(1).minimumScaleFactor(0.8).frame(width:width,alignment:anchor)
    }
    private func row(_ item:Contribution) -> some View {
        let color = !item.online ? muted : past ? accents[item.id - 1] : item.mine ? green : accents[0]
        return Button {selected=item.id} label: {
            HStack(spacing:12) {
                HStack(spacing:9) {
                    Image(systemName:"laptopcomputer").font(.system(size:16))
                        .frame(width:30,height:30).foregroundStyle(color)
                        .background(color.opacity(0.10),in:RoundedRectangle(cornerRadius:8))
                    Text(item.title).fontWeight(.semibold)
                    if item.mine {Image(systemName:"person.fill").font(.caption).foregroundStyle(green)}
                }.frame(width:146,alignment:.leading)
                if past {
                    col(item.layers,102)
                } else {
                    HStack(spacing:6) {
                        Circle().fill(item.online ? green : Color.gray).frame(width:7,height:7)
                        Text(item.label).font(.system(size:12,weight:.medium))
                    }.frame(width:102,alignment:.leading)
                }
                HStack(spacing:8) {
                    GeometryReader { frame in
                        Capsule().fill(line.opacity(0.68))
                            .overlay(alignment:.leading) {
                                Capsule().fill(color)
                                    .frame(width:frame.size.width * CGFloat(item.work) / CGFloat(max(1,total)))
                            }
                    }.frame(height:8)
                    Text(share(item.work)).font(.system(size:12,weight:.semibold)).frame(width:58,alignment:.trailing)
                }
                col("\(item.work)",75,.trailing).fontWeight(.semibold)
                col(past ? item.weights : item.seconds>0 ? decimal(item.seconds,2)+" s" : "—",90,.trailing)
                col(past ? item.peak : item.rate.map { decimal($0) } ?? "—",86,.trailing)
            }.monospacedDigit().padding(.horizontal,18).frame(height:past ? 49:39)
                .background(highlight == item.id ? color.opacity(0.07) : Color.white)
                .overlay(alignment:.bottom) { line.opacity(0.70).frame(height:0.5) }
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain).accessibilityAddTraits(highlight == item.id ? .isSelected:[])
    }
    private var footer: some View {
        HStack(spacing:8) {
            Image(systemName:"info.circle").foregroundStyle(green)
            if past {
                Text("Cada Mac procesó 10 entradas. Los porcentajes indican la proporción de capas. El ajuste LoRA se hizo en las capas 44–47.")
            } else if demo {
                Text(nodes.count > 4 ? "El tamaño de cada punto indica su velocidad. Elegí un nodo para simular su salida o regreso." : "Elegí un nodo para simular su salida o regreso. Conserva su aporte al salir.")
            } else if session.running {
                Text(session.message).lineLimit(1)
                Spacer()
                Text("Tiempo informado por nodo · ronda actual").lineLimit(1)
            } else {
                Text("Solo redes de confianza por VPN. Hasta ocho nodos de clasificación por coordinador.")
            }
            Spacer(minLength:0)
        }.font(.system(size:12)).foregroundStyle(muted).frame(height:20)
    }
}

private struct NetworkPlot: View {
    let nodes: [Contribution]
    let selected: Int
    let past: Bool
    let moving: Bool
    let action: (Int) -> Void

    private func point(_ i: Int, in size: CGSize) -> CGPoint {
        let n = nodes.count
        let cx=size.width/2, cy=size.height/2
        if n <= 4 {
            if n == 1 { return CGPoint(x:cx*1.6,y:cy) }
            let left = i%2==0
            let onSide = left ? (n+1)/2 : n/2
            let y = onSide==1 ? cy : i<2 ? cy*0.46 : cy*1.54
            return CGPoint(x:left ? cx*0.29 : cx*1.71, y:y)
        }
        let outer = n>36 ? 28 : n>16 ? 16 : n
        let mid = n>36 ? min(22,n-outer) : n-outer
        let ring = i<outer ? 0 : i<outer+mid ? 1 : 2
        let j = ring==0 ? i : ring==1 ? i-outer : i-outer-mid
        let count = [outer,mid,n-outer-mid][ring]
        let angle=2*Double.pi*Double(j)/Double(max(1,count))+Double(ring)*0.17
        let rx=[0.91,0.66,0.39][ring]
        let ry=[0.87,0.62,0.40][ring]
        return CGPoint(x:cx+cos(angle)*cx*rx,y:cy+sin(angle)*cy*ry)
    }

    var body: some View {
        GeometryReader { geo in
            let center=CGPoint(x:geo.size.width/2,y:geo.size.height/2)
            let small = nodes.count > 16
            let fastest = nodes.compactMap(\.rate).max() ?? 1
            ZStack {
                TimelineView(.animation(minimumInterval:1.0/24.0,paused:!moving)) { time in
                    Canvas { ctx,size in
                        for radius in stride(from:0.36,through:0.97,by:0.3) {
                            let ring=CGRect(x:center.x*(1-radius),y:center.y*(1-radius),
                                            width:size.width*radius,height:size.height*radius)
                            ctx.stroke(Path(ellipseIn:ring),with:.color(mint.opacity(0.13)),lineWidth:1)
                        }
                        for (i,node) in nodes.enumerated() {
                            let end=point(i,in:size)
                            var path=Path()
                            path.move(to:end); path.addLine(to:center)
                            let active=node.id==selected
                            let color=past ? accents[i] : mint
                            ctx.stroke(path,with:.color(color.opacity(!node.online ? 0.25 : active ? 0.98 : past ? 0.78 : 0.35)),
                                       style:StrokeStyle(lineWidth:active ? 2:1,dash:node.online ? []:[3,5]))
                            if moving && node.status=="training" {
                                let t=(time.date.timeIntervalSinceReferenceDate*0.56+Double(i)*0.21).truncatingRemainder(dividingBy:1)
                                let x=end.x+t*(center.x-end.x),y=end.y+t*(center.y-end.y)
                                ctx.fill(Path(ellipseIn:CGRect(x:x-2,y:y-2,width:4,height:4)),with:.color(mint))
                            }
                        }
                    }
                }.allowsHitTesting(false)
                ForEach(Array(nodes.enumerated()),id:\.element.id) { i, node in
                    let active = node.id==selected
                    let relative = node.online ? (node.rate ?? fastest * 0.35) / fastest : 0.0
                    let diameter: CGFloat = small ? 5 + relative * 6 : 9 + relative * 9
                    Button { action(node.id) } label: {
                        if nodes.count<=4 {
                            VStack(spacing:2) {
                                Image(systemName:"laptopcomputer").font(.system(size:17))
                                Text(node.title).font(.system(size:11,weight:.semibold))
                            }.frame(width:78,height:48)
                                .foregroundStyle(active ? ink : node.online ? Color.white:Color.gray)
                                .background(active ? mint : Color(red:0.13,green:0.32,blue:0.32),in:RoundedRectangle(cornerRadius:10))
                        } else {
                            Circle().fill(node.online ? active ? Color.white : mint : muted)
                                .frame(width:diameter,height:diameter)
                                .overlay(Circle().stroke(active ? mint : Color.clear,lineWidth:2).padding(-3))
                                .frame(width:small ? 16:24,height:small ? 16:24)
                                .contentShape(Circle())
                        }
                    }.buttonStyle(.plain).help(node.title+" · \(node.work) "+(past ? "capas" : "ejemplos"))
                        .accessibilityLabel(node.title+" · "+node.label)
                        .position(point(i,in:geo.size))
                }
                Image(systemName:past ? "square.3.layers.3d" : "server.rack")
                    .font(.system(size:small ? 15:21,weight:.medium)).foregroundStyle(mint)
                    .frame(width:small ? 38:52,height:small ? 38:52)
                    .background(ink,in:Circle()).overlay(Circle().stroke(mint.opacity(0.7),lineWidth:1.3))
                    .accessibilityLabel(past ? "Qwen 14B" : "Coordinador")
                    .position(center)
            }
        }
    }
}

private struct ConnectionView: View {
    @ObservedObject var session: Session
    @Binding var address: String
    let didStart: () -> Void
    @State private var key = ""
    @State private var shareLocation = false
    @State private var keepAwake = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 17) {
            Label("Conectar esta Mac", systemImage: "laptopcomputer")
                .font(.system(size: 23, weight: .bold))
            Text("Conectate a la VPN de tu equipo. Al unirte, tu Mac podrá entrenar el clasificador Qwen2.5 0,5B y devolver sus aportes hasta que te desconectes.")
                .foregroundStyle(muted).fixedSize(horizontal: false, vertical: true)
            VStack(alignment: .leading, spacing: 6) {
                Text("IP del coordinador").fontWeight(.medium)
                TextField("100.90.0.1", text: $address)
                    .accessibilityLabel("IP del coordinador")
            }
            VStack(alignment: .leading, spacing: 6) {
                Text("Clave de sesión").fontWeight(.medium)
                SecureField("Pegá la clave del coordinador", text: $key)
                    .accessibilityLabel("Clave de sesión")
                Text("La clave solo se usa en esta sesión.").foregroundStyle(muted).font(.caption)
            }
            VStack(alignment: .leading, spacing: 6) {
                Toggle("Compartir mi zona en esta conexión", isOn: $shareLocation)
                    .toggleStyle(.checkbox)
                Text("Si activás esta opción, el coordinador verá la ciudad de referencia de tu huso horario. Con permiso de macOS, se actualizará una vez a tu zona redondeada a 0,1°.")
                    .font(.caption).foregroundStyle(muted).fixedSize(horizontal: false, vertical: true)
            }
            PowerToggle(enabled: $keepAwake)
            Divider()
            HStack {
                Spacer()
                Button("Cancelar") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Conectar") {
                    session.start(ip: address, token: key, shareLocation: shareLocation, keepAwake: keepAwake)
                    keepAwake = false
                    key = ""
                    shareLocation = false
                    didStart()
                }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                    .disabled(session.running || address.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ||
                              key.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }.padding(26).frame(width: 450).controlSize(.large).tint(green)
    }
}

private struct LabPage: NSViewRepresentable {
    func makeNSView(context: Context) -> WKWebView {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        let view = WKWebView(frame: .zero, configuration: config)
        if let url = Bundle.main.url(forResource: "Laboratorio", withExtension: "html") {
            view.loadFileURL(url, allowingReadAccessTo: url)
        }
        return view
    }
    func updateNSView(_ view: WKWebView, context: Context) {}
}
