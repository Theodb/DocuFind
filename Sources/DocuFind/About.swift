import AppKit
import SwiftUI

/// Opens the custom About window from the app menu.
struct AboutButton: View {
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button("About DocuFind") {
            NSApp.activate(ignoringOtherApps: true)
            openWindow(id: "about")
        }
    }
}

/// The About window: the icon and the pixel wordmark over the launch screen's painted glow.
struct AboutView: View {
    private var version: String {
        let info = Bundle.main.infoDictionary
        return "Version \(info?["CFBundleShortVersionString"] as? String ?? "–") (\(info?["CFBundleVersion"] as? String ?? "–"))"
    }

    var body: some View {
        VStack(spacing: 16) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 96, height: 96)
            DocuFindBanner(width: 260)
                .accessibilityLabel("DocuFind")
            Text(version).font(.system(size: 12)).foregroundStyle(.secondary).monospacedDigit()
            Text("Find anything on your Mac by describing it")
                .font(.system(size: 13))
            Text("© 2026 Théo Deschamps-Berger · MIT License")
                .font(.system(size: 11)).foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 48).padding(.top, 36).padding(.bottom, 30)
        .frame(width: 380)
        .background(AboutBackdrop())
    }
}

private struct AboutBackdrop: View {
    var body: some View {
        ZStack {
            Color(nsColor: .windowBackgroundColor)
            // The seed keeps the app's earlier name, so the artwork stays the same.
            PaintedCoverView(key: "magnifind-about-glow", palette: .aura)
                .clipShape(Circle())
                .scaleEffect(1.1)
                .blur(radius: 50)
                .opacity(0.45)
        }
        .ignoresSafeArea()
    }
}

/// The About page in the main window: who made the app, the BidirLM model behind it, and how that model scores
/// on the public embedding leaderboards.
struct AboutPage: View {
    private var version: String {
        let info = Bundle.main.infoDictionary
        return "Version \(info?["CFBundleShortVersionString"] as? String ?? "–") (\(info?["CFBundleVersion"] as? String ?? "–"))"
    }

    var body: some View {
        SettingsPage(title: "About", subtitle: "Find anything on your Mac by describing it.") {
            SettingsSection("DocuFind") {
                SettingsSurface {
                    HStack(spacing: 18) {
                        Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 64, height: 64)
                        VStack(alignment: .leading, spacing: 6) {
                            DocuFindBanner(width: 180).accessibilityLabel("DocuFind")
                            Text(version).font(.system(size: 12)).foregroundStyle(.secondary).monospacedDigit()
                            InlineFlow(spacing: 3.5, lineSpacing: 2) {
                                Text("Made by")
                                HStack(spacing: 0) {
                                    AboutLink(title: "Théo Deschamps-Berger", url: URL(string: "https://www.linkedin.com/in/theodb")!, showsArrow: false)
                                    Text(".")
                                }
                                ForEach(["Free", "and", "open", "source", "under", "the", "MIT", "License."], id: \.self) { Text($0) }
                            }
                            .font(.system(size: 12.5))
                            link("Source code on GitHub", "https://github.com/Theodb/DocuFind")
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(18)
                }
            }
            SettingsSection("The search model") {
                SettingsSurface {
                    VStack(alignment: .leading, spacing: 10) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("BidirLM-Omni-2.5B-Embedding").font(.system(size: 14, weight: .semibold))
                            Text("BidirLM at Diabolocom Research × CentraleSupélec").font(.system(size: 12, weight: .medium)).foregroundStyle(.secondary)
                        }
                        VStack(alignment: .leading, spacing: 4) {
                            Text("An open embedding model that places text, images and audio in one shared space, so a few words can find a photo or a recording.")
                                .font(.system(size: 12.5)).foregroundStyle(.secondary).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
                            InlineFlow(spacing: 3.5, lineSpacing: 2) {
                                Text("Released by")
                                HStack(spacing: 0) {
                                    AboutLink(title: "Nicolas Boizard", url: URL(string: "https://www.linkedin.com/in/nicolas-boizard/")!, showsArrow: false)
                                    Text(",")
                                }
                                HStack(spacing: 0) {
                                    AboutLink(title: "Théo Deschamps-Berger", url: URL(string: "https://www.linkedin.com/in/theodb")!, showsArrow: false)
                                    Text(",")
                                }
                                Text("Hippolyte Gisserot-Boukhlef,")
                                Text("Céline Hudelot")
                                Text("and")
                                Text("Pierre Colombo.")
                            }
                            .font(.system(size: 12.5)).foregroundStyle(.secondary)
                        }
                        HStack(spacing: 16) {
                            link("BidirLM on Hugging Face", "https://huggingface.co/BidirLM")
                            link("Paper on arXiv", "https://arxiv.org/abs/2604.02045")
                        }
                        Divider().padding(.vertical, 4)
                        // Kept apart from the model's credits: the conversion is DocuFind's work, not the research team's.
                        Text("For DocuFind, the model runs natively on Apple Silicon GPU via 8-bit MLX — matching the original model at 0.997+ with zero Neural Engine compilation.")
                            .font(.system(size: 12.5)).foregroundStyle(.secondary).lineSpacing(2).fixedSize(horizontal: false, vertical: true)
                        link("MLX version on Hugging Face", "https://huggingface.co/BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-8bit")
                    }
                    .padding(18)
                }
            }
            SettingsSection("Results") {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 12) {
                        result("MAEB", "Audio", score: "52.4", standing: "#1 open data · #2 overall", palette: .recordings)
                        result("MIEB", "Images", score: "56.0", standing: "#1 open data · #4 overall", palette: .photos)
                        result("MTEB", "Text", score: "63.5", standing: "#2 with open training data", palette: .documents)
                    }
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Rankings among models under 3B parameters from the MTEB leaderboard (December 2026): MAEB (30 audio tasks in 159 languages), MIEB lite (51 image-text tasks in 41 languages, averaged by task type), and MTEB Multilingual v2.")
                            .font(.system(size: 11.5)).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        link("MTEB leaderboard", "https://huggingface.co/spaces/mteb/leaderboard")
                    }
                    .padding(.horizontal, 4)
                }
            }
        }
    }

    private func result(_ benchmark: String, _ kind: String, score: String, standing: String, palette: CoverPalette) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Circle().fill(MagniSidebar.gradient(palette)).frame(width: 9, height: 9)
                Text("\(kind) (\(benchmark))").font(.system(size: 12, weight: .semibold))
            }
            Text(score).font(.system(size: 30, weight: .semibold)).monospacedDigit()
            Text(standing).font(.system(size: 11.5, weight: .medium)).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(.background.opacity(0.6), in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(Color(nsColor: .separatorColor).opacity(0.25)))
        .accessibilityElement(children: .combine)
    }

    private func link(_ title: String, _ address: String) -> some View {
        AboutLink(title: title, url: URL(string: address)!)
    }
}

/// An external link with subtle macOS hover affordance: pointing-hand cursor, soft underline,
/// and an optional gentle diagonal nudge on the external arrow.
private struct AboutLink: View {
    let title: String
    let url: URL
    var showsArrow = true
    @State private var hovering = false

    var body: some View {
        Link(destination: url) {
            HStack(spacing: 4) {
                Text(title)
                    .underline(hovering, color: Color.accentColor.opacity(0.65))
                if showsArrow {
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 10, weight: .semibold))
                        .offset(x: hovering ? 1.5 : 0, y: hovering ? -1.5 : 0)
                }
            }
            .font(.system(size: showsArrow ? 12 : 12.5, weight: .medium))
            .foregroundStyle(Color.accentColor.opacity(hovering ? 1 : 0.88))
            .padding(.horizontal, showsArrow ? 6 : 4)
            .padding(.vertical, showsArrow ? 3 : 1)
            .background(RoundedRectangle(cornerRadius: showsArrow ? 6 : 5, style: .continuous).fill(Color.accentColor.opacity(hovering ? 0.10 : 0)))
            .padding(.horizontal, showsArrow ? -6 : -4)
            .padding(.vertical, showsArrow ? -3 : -1)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { over in
            if over != hovering {
                if over { NSCursor.pointingHand.push() } else { NSCursor.pop() }
            }
            withAnimation(.easeOut(duration: 0.14)) { hovering = over }
        }
        .onDisappear {
            if hovering {
                NSCursor.pop()
                hovering = false
            }
        }
    }
}

/// Wrapping inline flow layout so interactive linked names sit naturally inside prose across window widths.
private struct InlineFlow: Layout {
    var spacing: CGFloat = 4
    var lineSpacing: CGFloat = 2

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, lineHeight: CGFloat = 0, totalWidth: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > maxWidth {
                x = 0
                y += lineHeight + lineSpacing
                lineHeight = 0
            }
            x += size.width + spacing
            totalWidth = max(totalWidth, x - spacing)
            lineHeight = max(lineHeight, size.height)
        }
        return CGSize(width: min(maxWidth, totalWidth), height: y + lineHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, lineHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += lineHeight + lineSpacing
                lineHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            lineHeight = max(lineHeight, size.height)
        }
    }
}
