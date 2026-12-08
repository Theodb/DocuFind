import SwiftUI

/// The parts of setup, each with its own bar: the fast uv MLX runtime and the search model download.
/// MLX loads weights directly via mmap with zero compilation, so setup finishes as soon as the download completes.
struct SetupProgressView: View {
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            row(title: "Runtime", icon: "arrow.down.circle", done: model.dependenciesReady, fraction: model.runtimeProgress ?? 0,
                detail: model.dependenciesReady ? "Installed" : (model.runtimeStep.isEmpty ? "Waiting to start…" : model.runtimeStep))
            row(title: "Search model", icon: "arrow.down.circle", done: model.modelDownloaded && model.modelPrepared,
                fraction: model.modelDownload?.fraction ?? 0,
                detail: (model.modelDownloaded && model.modelPrepared) ? "Ready" : model.modelDownload?.detail() ?? "Starts in a moment…")
        }
    }

    private func row(title: String, icon: String, done: Bool, fraction: Double, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: done ? "checkmark.circle.fill" : icon)
                    .foregroundStyle(done ? Color.green : Color.secondary)
                Text(title).font(.system(size: 13, weight: .semibold))
                Spacer()
                if !done { Text("\(Int(fraction * 100))%").font(.system(size: 12)).foregroundStyle(.secondary).monospacedDigit() }
            }
            ProgressView(value: done ? 1 : fraction).progressViewStyle(.linear)
                .animation(.easeOut(duration: 0.3), value: fraction)
            Text(detail).font(.system(size: 11.5)).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(done ? "Done" : "\(Int(fraction * 100)) percent, \(detail)")
    }
}
