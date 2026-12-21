import AppKit
import Foundation

@main
private struct SatSceneInstallerMain {
    static func main() {
        let application = NSApplication.shared
        application.setActivationPolicy(.regular)
        let delegate = InstallerDelegate()
        application.delegate = delegate
        application.run()
    }
}

private enum InstallerUpdate {
    case stage(String)
    case output(String)
}

private final class InstallerDelegate: NSObject, NSApplicationDelegate {
    private var window: NSWindow!
    private var statusLabel: NSTextField!
    private var activityTextView: NSTextView!
    private var errorLabel: NSTextField!
    private var progressIndicator: NSProgressIndicator!
    private var installButton: NSButton!
    private var quitButton: NSButton!
    private var isInstalling = false
    private var isInstalled = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildWindow()
        NSApplication.shared.activate(ignoringOtherApps: true)
        window.makeKeyAndOrderFront(nil)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func buildWindow() {
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 680, height: 650),
            styleMask: [.titled, .closable],
            backing: .buffered,
            defer: false,
        )
        window.title = "Install SatScene Studio"
        window.center()

        let logo = StudioAnimationView()
        logo.translatesAutoresizingMaskIntoConstraints = false
        NSLayoutConstraint.activate([
            logo.widthAnchor.constraint(equalToConstant: 104),
            logo.heightAnchor.constraint(equalToConstant: 104),
        ])

        let title = NSTextField(labelWithString: "SatScene Studio")
        title.font = .systemFont(ofSize: 28, weight: .semibold)
        let subtitle = NSTextField(labelWithString: "Your local geospatial intelligence workspace")
        subtitle.font = .systemFont(ofSize: 14)
        subtitle.textColor = .secondaryLabelColor
        let brandText = NSStackView(views: [title, subtitle])
        brandText.orientation = .vertical
        brandText.alignment = .leading
        brandText.spacing = 7
        let header = NSStackView(views: [logo, brandText])
        header.orientation = .horizontal
        header.alignment = .centerY
        header.spacing = 20

        statusLabel = NSTextField(wrappingLabelWithString: "Install SatScene Studio on this Mac.")
        statusLabel.font = .systemFont(ofSize: 15, weight: .medium)

        #if arch(arm64)
        let packageList =
            "Python 3.12 | PyTorch | timm | FastAPI | DuckDB | Rasterio | PyWebView | Ultralytics | MLX + MLX-VLM | 3 classifiers | Qwen2.5-VL (~5.6 GB)"
        #else
        let packageList =
            "Python 3.12 | PyTorch | timm | FastAPI | DuckDB | Rasterio | PyWebView | Ultralytics | 3 classifiers"
        #endif
        let packageSummary = NSTextField(wrappingLabelWithString: "Packages and models: \(packageList)")
        packageSummary.font = .systemFont(ofSize: 12)
        packageSummary.textColor = .secondaryLabelColor

        let activityHeading = NSTextField(labelWithString: "INSTALLATION ACTIVITY")
        activityHeading.font = .systemFont(ofSize: 11, weight: .semibold)
        activityHeading.textColor = .secondaryLabelColor

        activityTextView = NSTextView()
        activityTextView.isEditable = false
        activityTextView.isSelectable = true
        activityTextView.isRichText = false
        activityTextView.drawsBackground = true
        activityTextView.backgroundColor = .textBackgroundColor
        activityTextView.textColor = .secondaryLabelColor
        activityTextView.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
        activityTextView.textContainerInset = NSSize(width: 10, height: 8)
        activityTextView.frame = NSRect(x: 0, y: 0, width: 600, height: 210)
        activityTextView.minSize = NSSize(width: 0, height: 210)
        activityTextView.maxSize = NSSize(
            width: CGFloat.greatestFiniteMagnitude,
            height: CGFloat.greatestFiniteMagnitude,
        )
        activityTextView.isVerticallyResizable = true
        activityTextView.isHorizontallyResizable = false
        activityTextView.textContainer?.containerSize = NSSize(
            width: 600,
            height: CGFloat.greatestFiniteMagnitude,
        )
        activityTextView.textContainer?.widthTracksTextView = true

        let activityScrollView = NSScrollView()
        activityScrollView.hasVerticalScroller = true
        activityScrollView.borderType = .bezelBorder
        activityScrollView.documentView = activityTextView
        activityScrollView.translatesAutoresizingMaskIntoConstraints = false

        progressIndicator = NSProgressIndicator()
        progressIndicator.style = .bar
        progressIndicator.isIndeterminate = true
        progressIndicator.isHidden = true

        errorLabel = NSTextField(wrappingLabelWithString: "")
        errorLabel.font = .systemFont(ofSize: 11)
        errorLabel.textColor = .systemRed
        errorLabel.isHidden = true

        installButton = NSButton(
            title: "Install SatScene Studio",
            target: self,
            action: #selector(installButtonPressed),
        )
        installButton.bezelStyle = .rounded
        installButton.keyEquivalent = "\r"

        quitButton = NSButton(title: "Quit", target: self, action: #selector(quitButtonPressed))
        quitButton.bezelStyle = .rounded

        let buttonSpacer = NSView()
        let buttons = NSStackView(views: [quitButton, buttonSpacer, installButton])
        buttons.orientation = .horizontal
        buttons.alignment = .centerY
        buttonSpacer.setContentHuggingPriority(.defaultLow, for: .horizontal)

        let divider = NSBox()
        divider.boxType = .separator

        let content = NSStackView(
            views: [
                header,
                divider,
                statusLabel,
                packageSummary,
                progressIndicator,
                activityHeading,
                activityScrollView,
                errorLabel,
                buttons,
            ],
        )
        content.orientation = .vertical
        content.alignment = .leading
        content.spacing = 12
        content.translatesAutoresizingMaskIntoConstraints = false

        guard let view = window.contentView else { return }
        view.addSubview(content)
        NSLayoutConstraint.activate([
            content.leadingAnchor.constraint(equalTo: view.leadingAnchor, constant: 28),
            content.trailingAnchor.constraint(equalTo: view.trailingAnchor, constant: -28),
            content.topAnchor.constraint(equalTo: view.topAnchor, constant: 28),
            content.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -24),
            divider.widthAnchor.constraint(equalTo: content.widthAnchor),
            statusLabel.widthAnchor.constraint(equalTo: content.widthAnchor),
            packageSummary.widthAnchor.constraint(equalTo: content.widthAnchor),
            progressIndicator.widthAnchor.constraint(equalTo: content.widthAnchor),
            activityScrollView.widthAnchor.constraint(equalTo: content.widthAnchor),
            activityScrollView.heightAnchor.constraint(equalToConstant: 210),
            errorLabel.widthAnchor.constraint(equalTo: content.widthAnchor),
            buttons.widthAnchor.constraint(equalTo: content.widthAnchor),
        ])
        appendActivity("Ready to install the SatScene Studio runtime and packages.")
    }

    @objc private func installButtonPressed() {
        if isInstalled {
            openInstalledApp()
        } else if !isInstalling {
            beginInstallation()
        }
    }

    @objc private func quitButtonPressed() {
        NSApplication.shared.terminate(nil)
    }

    private func beginInstallation() {
        isInstalling = true
        errorLabel.stringValue = ""
        errorLabel.isHidden = true
        statusLabel.stringValue = "Preparing a private Python runtime..."
        appendActivity("Starting installation...")
        installButton.title = "Installing..."
        installButton.isEnabled = false
        quitButton.isEnabled = false
        progressIndicator.isHidden = false
        progressIndicator.startAnimation(nil)

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            do {
                try InstallerOperations.install { update in
                    DispatchQueue.main.async {
                        guard let self else { return }
                        switch update {
                        case .stage(let message):
                            self.statusLabel.stringValue = message
                            self.appendActivity(message)
                        case .output(let message):
                            self.appendActivity(message)
                        }
                    }
                }
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.statusLabel.stringValue = "Installation complete. SatScene Studio is ready."
                    self.appendActivity("Installation complete. Opening SatScene Studio...")
                    self.isInstalled = true
                    self.isInstalling = false
                    self.installButton.title = "Open SatScene Studio"
                    self.installButton.isEnabled = true
                    self.quitButton.isEnabled = true
                    self.progressIndicator.stopAnimation(nil)
                    self.progressIndicator.isHidden = true
                    self.openInstalledApp()
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self else { return }
                    self.statusLabel.stringValue = "Installation could not be completed."
                    self.appendActivity("Installation failed: \(error.localizedDescription)")
                    self.errorLabel.stringValue =
                        "See the activity above or installer log:\n\(InstallerOperations.logPath.path)"
                    self.errorLabel.isHidden = false
                    self.isInstalling = false
                    self.installButton.title = "Retry Install"
                    self.installButton.isEnabled = true
                    self.quitButton.isEnabled = true
                    self.progressIndicator.stopAnimation(nil)
                    self.progressIndicator.isHidden = true
                }
            }
        }
    }

    private func appendActivity(_ message: String) {
        let line = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !line.isEmpty else { return }
        let entry = NSAttributedString(
            string: "\(line)\n",
            attributes: [
                .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular),
                .foregroundColor: activityColor(for: line),
            ],
        )
        activityTextView.textStorage?.append(entry)
        let end = (activityTextView.string as NSString).length
        activityTextView.scrollRangeToVisible(NSRange(location: end, length: 0))
    }

    private func activityColor(for line: String) -> NSColor {
        if line.hasPrefix("PASS:") {
            return .systemGreen
        }
        if line.hasPrefix("WARN:") || line.hasPrefix("SKIP:") {
            return .systemOrange
        }
        if line.hasPrefix("FAIL:") {
            return .systemRed
        }
        return .secondaryLabelColor
    }

    private func openInstalledApp() {
        guard NSWorkspace.shared.open(InstallerOperations.installedAppPath) else {
            errorLabel.stringValue = "The installed app could not be opened. Find it in ~/Applications."
            errorLabel.isHidden = false
            return
        }
    }
}

private final class StudioAnimationView: NSView {
    private let iconImage: NSImage? = {
        guard let resources = Bundle.main.resourceURL else { return nil }
        return NSImage(contentsOf: resources.appendingPathComponent("SatSceneStudio.icns"))
    }()
    private var orbitPhase: CGFloat = 0
    private var animationTimer: Timer?

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        if window != nil, animationTimer == nil {
            animationTimer = Timer.scheduledTimer(withTimeInterval: 1.0 / 30.0, repeats: true) {
                [weak self] _ in
                guard let self else { return }
                self.orbitPhase += 0.035
                self.needsDisplay = true
            }
        } else if window == nil {
            animationTimer?.invalidate()
            animationTimer = nil
        }
    }

    deinit {
        animationTimer?.invalidate()
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        let iconRect = bounds.insetBy(dx: 12, dy: 12)
        iconImage?.draw(in: iconRect, from: .zero, operation: .sourceOver, fraction: 1)

        let orbitRect = bounds.insetBy(dx: 4, dy: 4)
        let orbit = NSBezierPath(ovalIn: orbitRect)
        orbit.lineWidth = 1.5
        NSColor.systemTeal.withAlphaComponent(0.55).setStroke()
        orbit.stroke()

        let center = NSPoint(x: bounds.midX, y: bounds.midY)
        let satellitePoint = NSPoint(
            x: center.x + cos(orbitPhase) * orbitRect.width / 2,
            y: center.y + sin(orbitPhase) * orbitRect.height / 2,
        )
        let satellite = NSBezierPath(
            roundedRect: NSRect(
                x: satellitePoint.x - 4,
                y: satellitePoint.y - 4,
                width: 8,
                height: 8,
            ),
            xRadius: 2,
            yRadius: 2,
        )
        NSColor.systemOrange.setFill()
        satellite.fill()
    }
}

private enum InstallerOperations {
    static let logPath = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Logs/SatScene Studio Installer.log")
    static let installedAppPath = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Applications/SatScene Studio.app")

    private static var supportPath: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/SatScene Studio")
    }

    static func install(progress: (InstallerUpdate) -> Void) throws {
        let fileManager = FileManager.default
        guard let resources = Bundle.main.resourceURL else {
            throw InstallerFailure(message: "Installer resources are missing.")
        }

        try fileManager.createDirectory(
            at: logPath.deletingLastPathComponent(),
            withIntermediateDirectories: true,
        )
        try Data().write(to: logPath, options: .atomic)

        let sourcePath = supportPath.appendingPathComponent("source")
        try fileManager.createDirectory(at: supportPath, withIntermediateDirectories: true)
        progress(.stage("Copying SatScene Studio files..."))
        try run(
            executable: URL(fileURLWithPath: "/usr/bin/ditto"),
            arguments: [
                resources.appendingPathComponent("SatSceneStudio").path,
                sourcePath.path,
            ],
            currentDirectory: resources,
            progress: progress,
        )

        progress(.stage("Preparing the bundled Python package manager..."))
        let uvPath = try installUv(progress: progress)
        let virtualEnvironment = supportPath.appendingPathComponent(".venv")
        let pythonPath = virtualEnvironment.appendingPathComponent("bin/python")

        progress(.stage("Preparing the private Python runtime..."))
        try run(
            executable: uvPath,
            arguments: ["venv", "--clear", "--python", "3.12", virtualEnvironment.path],
            currentDirectory: sourcePath,
            progress: progress,
        )

        progress(.stage("Downloading and installing SatScene Studio packages..."))
        try run(
            executable: uvPath,
            arguments: [
                "pip", "install", "--verbose", "--python", pythonPath.path,
                "--require-hashes", "--requirements",
                sourcePath.appendingPathComponent("requirements-installer.lock").path,
            ],
            currentDirectory: sourcePath,
            progress: progress,
        )

        try run(
            executable: uvPath,
            arguments: [
                "pip", "install", "--verbose", "--python", pythonPath.path,
                "--no-deps", "--no-build-isolation", "--editable", sourcePath.path,
            ],
            currentDirectory: sourcePath,
            progress: progress,
        )

        progress(.stage("Downloading and validating classification and Qwen models..."))
        try run(
            executable: pythonPath,
            arguments: [
                "-m", "satscene.installer_models",
                "--project-root", sourcePath.path,
            ],
            currentDirectory: sourcePath,
            progress: progress,
        )

        progress(.stage("Adding SatScene Studio to your Applications folder..."))
        let appTemplate = resources.appendingPathComponent("SatSceneDesktop.app")
        try fileManager.createDirectory(
            at: installedAppPath.deletingLastPathComponent(),
            withIntermediateDirectories: true,
        )
        try run(
            executable: URL(fileURLWithPath: "/usr/bin/ditto"),
            arguments: [appTemplate.path, installedAppPath.path],
            currentDirectory: resources,
            progress: progress,
        )
    }

    private static func installUv(progress: (InstallerUpdate) -> Void) throws -> URL {
        let toolsDirectory = supportPath.appendingPathComponent("installer-tools")
        let executable = toolsDirectory.appendingPathComponent("uv")
        if FileManager.default.isExecutableFile(atPath: executable.path) {
            return executable
        }

        guard let resources = Bundle.main.resourceURL else {
            throw InstallerFailure(message: "Installer resources are missing.")
        }
        let bundledExecutable = resources.appendingPathComponent("uv")
        guard FileManager.default.isExecutableFile(atPath: bundledExecutable.path) else {
            throw InstallerFailure(message: "The bundled Python package manager is missing.")
        }

        try FileManager.default.createDirectory(at: toolsDirectory, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: bundledExecutable, to: executable)
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755],
            ofItemAtPath: executable.path,
        )
        try run(
            executable: executable,
            arguments: ["--version"],
            currentDirectory: toolsDirectory,
            progress: progress,
        )
        return executable
    }

    private static func run(
        executable: URL,
        arguments: [String],
        currentDirectory: URL,
        progress: (InstallerUpdate) -> Void,
    ) throws {
        let process = Process()
        let output = Pipe()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = currentDirectory
        process.standardOutput = output
        process.standardError = output

        do {
            try process.run()
        } catch {
            throw InstallerFailure(message: "Could not run \(executable.lastPathComponent): \(error.localizedDescription)")
        }

        var captured = Data()
        while true {
            let chunk = output.fileHandleForReading.availableData
            if chunk.isEmpty {
                break
            }
            captured.append(chunk)
            if let text = String(data: chunk, encoding: .utf8) {
                for line in text.split(whereSeparator: \.isNewline) {
                    progress(.output(String(line).trimmingCharacters(in: .whitespacesAndNewlines)))
                }
            }
        }
        process.waitUntilExit()

        let logEntry = String(data: captured, encoding: .utf8) ?? ""
        if !logEntry.isEmpty {
            try appendToLog(logEntry)
        }
        guard process.terminationStatus == 0 else {
            let detail = logEntry.split(whereSeparator: \.isNewline).suffix(4).joined(separator: "\n")
            throw InstallerFailure(
                message: "\(executable.lastPathComponent) failed (exit \(process.terminationStatus)).\n\(detail)",
            )
        }
    }

    private static func appendToLog(_ text: String) throws {
        let handle = try FileHandle(forWritingTo: logPath)
        defer { handle.closeFile() }
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(text.utf8))
    }
}

private struct InstallerFailure: LocalizedError {
    let message: String

    var errorDescription: String? { message }
}
