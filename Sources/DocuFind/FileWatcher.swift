import CoreServices
import Foundation

/// Watches folders with FSEvents and reports the changed paths in batches,
/// once things have been quiet for a moment.
final class FileWatcher {
    private var stream: FSEventStreamRef?
    private let queue = DispatchQueue(label: "DocuFind file watcher")
    private var pending = Set<String>()
    private var flush: DispatchWorkItem?
    private var firstPendingAt: Date?
    private let ignoredPrefixes: [String]
    private let watchedRoots: Set<String>
    private let quiet: TimeInterval
    private let onChange: @Sendable ([String]) -> Void
    private let onReported: @Sendable (FSEventStreamEventId) -> Void
    private var latestEventId: FSEventStreamEventId = 0

    private static let excludedComponents: Set<String> = [
        "node_modules", "__pycache__", "venv", "env", "site-packages", "DerivedData",
    ]

    /// - Parameters:
    ///   - quiet: How long to wait after the last change before reporting.
    ///   - ignoring: Folders whose changes never matter, such as the index's own folder.
    ///   - since: Replays changes made after this event, such as while the app was closed. Nil starts from now.
    ///   - onReported: Called with the last event reported to `onChange`, to save as the next `since`.
    init(paths: [String], quiet: TimeInterval, ignoring: [String], since: FSEventStreamEventId? = nil,
         onChange: @escaping @Sendable ([String]) -> Void, onReported: @escaping @Sendable (FSEventStreamEventId) -> Void = { _ in }) {
        self.quiet = quiet
        self.onChange = onChange
        self.onReported = onReported
        ignoredPrefixes = ignoring.map { $0.hasSuffix("/") ? $0 : $0 + "/" }
        watchedRoots = Set(paths.map { $0.hasSuffix("/") && $0.count > 1 ? String($0.dropLast()) : $0 })
        guard !paths.isEmpty else { return }
        var context = FSEventStreamContext(version: 0, info: Unmanaged.passUnretained(self).toOpaque(),
                                           retain: nil, release: nil, copyDescription: nil)
        let callback: FSEventStreamCallback = { _, info, count, paths, flags, ids in
            guard let info else { return }
            let watcher = Unmanaged<FileWatcher>.fromOpaque(info).takeUnretainedValue()
            let list = Unmanaged<CFArray>.fromOpaque(paths).takeUnretainedValue() as? [String] ?? []
            let flagList = (0..<count).map { flags[$0] }
            let latest = (0..<count).map { ids[$0] }.max() ?? 0
            watcher.received(Array(list.prefix(count)), flags: flagList, latest: latest)
        }
        let flags = FSEventStreamCreateFlags(kFSEventStreamCreateFlagFileEvents | kFSEventStreamCreateFlagUseCFTypes
                                             | kFSEventStreamCreateFlagNoDefer | kFSEventStreamCreateFlagIgnoreSelf)
        stream = FSEventStreamCreate(nil, callback, &context, paths as CFArray,
                                     since ?? FSEventStreamEventId(kFSEventStreamEventIdSinceNow), 1.0, flags)
        if let stream {
            FSEventStreamSetDispatchQueue(stream, queue)
            FSEventStreamStart(stream)
        }
    }

    deinit { stop() }

    func stop() {
        guard let stream else { return }
        FSEventStreamStop(stream)
        FSEventStreamInvalidate(stream)
        FSEventStreamRelease(stream)
        self.stream = nil
        queue.sync { flush?.cancel() }
    }

    /// Runs on the watcher's queue.
    private func received(_ paths: [String], flags: [FSEventStreamEventFlags], latest: FSEventStreamEventId) {
        latestEventId = max(latestEventId, latest)
        let dirChangeMask = FSEventStreamEventFlags(
            kFSEventStreamEventFlagItemCreated | kFSEventStreamEventFlagItemRemoved | kFSEventStreamEventFlagItemRenamed
        )
        var relevant: [String] = []
        relevant.reserveCapacity(paths.count)
        for (index, raw) in paths.enumerated() {
            let path = raw.hasSuffix("/") && raw.count > 1 ? String(raw.dropLast()) : raw
            let eventFlag = index < flags.count ? flags[index] : 0
            // Never let a root-level FSEvents blip silently re-walk an entire home folder in the background.
            if watchedRoots.contains(path) { continue }
            // Ignore pure directory-metadata touches (e.g. Finder updating mtime/xattr on a parent folder).
            if (eventFlag & FSEventStreamEventFlags(kFSEventStreamEventFlagItemIsDir)) != 0,
               (eventFlag & dirChangeMask) == 0 {
                continue
            }
            if ignoredPrefixes.contains(where: { path.hasPrefix($0) || path + "/" == $0 }) { continue }
            let components = path.split(separator: "/")
            if components.contains(where: { $0.hasPrefix(".") || Self.excludedComponents.contains(String($0)) }) { continue }
            relevant.append(path)
        }
        guard !relevant.isEmpty else { return }
        pending.formUnion(relevant)
        if firstPendingAt == nil { firstPendingAt = Date() }
        flush?.cancel()
        // Wait for quiet, but don't hold changes back for ever while something keeps writing.
        let waited = Date().timeIntervalSince(firstPendingAt ?? Date())
        let delay = waited > quiet * 6 ? 0 : quiet
        let work = DispatchWorkItem { [weak self] in
            guard let self, !self.pending.isEmpty else { return }
            let batch = Self.collapse(Array(self.pending), roots: self.watchedRoots)
            self.pending.removeAll()
            self.firstPendingAt = nil
            guard !batch.isEmpty else { return }
            self.onChange(batch)
            self.onReported(self.latestEventId)
        }
        flush = work
        queue.asyncAfter(deadline: .now() + delay, execute: work)
    }

    /// Drops paths inside another reported folder, and caps the batch: a huge change
    /// becomes its common parent folders (without ever collapsing all the way up to a watched root).
    static func collapse(_ paths: [String], roots: Set<String> = []) -> [String] {
        let sorted = Set(paths).sorted()
        var kept: [String] = []
        for path in sorted where !kept.contains(where: { path.hasPrefix($0 + "/") }) { kept.append(path) }
        guard kept.count > 500 else { return kept }
        let parents = Set(kept.map { path -> String in
            let parent = URL(fileURLWithPath: path).deletingLastPathComponent().path
            return roots.contains(parent) ? path : parent
        })
        return Array(parents).sorted()
    }
}
