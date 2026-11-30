import Foundation

/// What produced the run: the engine's preference domains, Sogou's
/// `UserPreferences.plist`, the files it learns words into, and any
/// asynchronously downloaded neural models or hot dictionaries, recorded in
/// the journal's meta line so a report proves the exact state measured.
enum EngineState {
    /// Preference domains read wholesale (filtered to JSON-safe values).
    private static let prefDomains: [String: [String]] = [
        "apple": [
            "com.apple.inputmethod.CoreChineseEngineFramework",
            "com.apple.inputmethod.SCIM.ITABC",
        ],
        "sogou": ["com.sogou.inputmethod.sogou"],
        "baidu": ["com.baidu.inputmethod.BaiduIM"],
    ]

    /// Files each engine learns the user's words into, relative to ~/Library.
    private static let learnedFiles: [String: [String]] = [
        "apple": [
            "Dictionaries/DynamicPhraseLexicon_zh_Hans.db",
        ],
        "sogou": [
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_usr.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_usr_a_bigram.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_usr_dca_bigram.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_usrbg.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_s3_usrbg.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_s4_usrbg.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_cm.bin",
            "Application Support/Sogou/InputMethod/SogouPY.users/CellRecord.dat",
            "Application Support/Sogou/InputMethod/SogouPY/UserPreferences.plist",
        ],
        "baidu": [
            "Application Support/BaiduInput/userdict/usr3user.bin",
            "Application Support/BaiduInput/userdict/usr3cell.bin",
            "Application Support/BaiduInput/userdict/black_white_dict2.bin",
        ],
    ]

    /// Asynchronously downloaded dictionaries/assets whose presence determines
    /// whether the engine is running its full stack or an install-time fallback.
    private static let downloadedAssets: [String: [String]] = [
        "sogou": [
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_cell.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_gd_ext.bin",
            "Application Support/Sogou/InputMethod/SogouPY/sgim_hot_ext.bin",
            "Application Support/Sogou/InputMethod/SogouPY/newExtDict/hotcell_dict.scel",
        ],
    ]

    /// Minimum total bytes of downloaded Sogou neural model directories
    /// (e.g. `models/gen_*`, `models/lang_*`, observed ~460 MB) required to
    /// consider Sogou's on-device generative typing stack ready.
    static let sogouMinModelBytes: Int64 = 50 * 1024 * 1024

    /// Scan Sogou's known data/cache/app roots for downloaded `models/`
    /// subdirectories (e.g. `gen_f2_v50_g1`, `lang_f2_v50`) and return
    /// `[path: totalBytes]`.
    static func sogouDownloadedModels() -> [String: Int64] {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser
        let roots: [URL] = [
            home.appendingPathComponent("Library/Application Support/Sogou"),
            home.appendingPathComponent("Library/Caches/com.sogou.inputmethod.sogou"),
            home.appendingPathComponent("Library/Caches/Sogou"),
            URL(fileURLWithPath: "/Users/Shared/Sogou"),
            URL(fileURLWithPath: "/Library/Input Methods/SogouInput.app"),
        ]
        var found: [String: Int64] = [:]
        for root in roots where fm.fileExists(atPath: root.path) {
            guard let enumerator = fm.enumerator(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for case let url as URL in enumerator {
                let isDir = (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
                guard isDir else { continue }
                let name = url.lastPathComponent.lowercased()
                if name == "models" {
                    if let subdirs = try? fm.contentsOfDirectory(
                        at: url, includingPropertiesForKeys: [.isDirectoryKey])
                    {
                        for sub in subdirs {
                            let subIsDir = (try? sub.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
                            if subIsDir {
                                found[sub.path] = directoryBytes(at: sub)
                            }
                        }
                    }
                    enumerator.skipDescendants()
                }
            }
        }
        return found
    }

    private static func directoryBytes(at root: URL) -> Int64 {
        let fm = FileManager.default
        guard let enumerator = fm.enumerator(
            at: root,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: []
        ) else { return 0 }
        var total: Int64 = 0
        for case let file as URL in enumerator {
            guard let vals = try? file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
                vals.isRegularFile == true,
                let size = vals.fileSize
            else { continue }
            total += Int64(size)
        }
        return total
    }

    /// Total bytes across all discovered downloaded Sogou neural models.
    static func sogouDownloadedModelBytes() -> Int64 {
        sogouDownloadedModels().values.reduce(0, +)
    }

    /// Inspect Sogou's kernel resource directory for writability and compiled
    /// `*.serdata.bin.*` bigram/system-dictionary cache files. Making this
    /// directory read-only or deleting its serdata files silently disables
    /// Sogou's local bigram LM.
    static func sogouKernelCacheStatus() -> [String: Any] {
        let fm = FileManager.default
        let dir = "/Library/Input Methods/SogouInput.app/Contents/Resources/SogouImeKernelResources.bundle/SogouInput"
        let exists = fm.fileExists(atPath: dir)
        let writable = fm.isWritableFile(atPath: dir)
        var serdata: [String: Int] = [:]
        if let items = try? fm.contentsOfDirectory(atPath: dir) {
            for item in items where item.contains("serdata.bin") {
                let full = (dir as NSString).appendingPathComponent(item)
                if let attrs = try? fm.attributesOfItem(atPath: full),
                    let size = attrs[.size] as? Int
                {
                    serdata[item] = size
                }
            }
        }
        return [
            "dir_exists": exists,
            "dir_writable": writable,
            "serdata_files": serdata,
        ]
    }

    private static func statFiles(_ relatives: [String]) -> [String: Any] {
        let fm = FileManager.default
        let home = fm.homeDirectoryForCurrentUser.appendingPathComponent("Library")
        var files: [String: Any] = [:]
        for relative in relatives {
            let url = home.appendingPathComponent(relative)
            guard let attrs = try? fm.attributesOfItem(atPath: url.path) else {
                files[relative] = ["exists": false]
                continue
            }
            files[relative] = [
                "exists": true,
                "size": attrs[.size] as? Int ?? 0,
                "mtime": ISO8601DateFormatter().string(
                    from: attrs[.modificationDate] as? Date ?? .distantPast),
            ]
        }
        return files
    }

    /// The engine's settings, learned-state files, and downloaded models,
    /// JSON-serializable.
    static func snapshot(engine: String) -> [String: Any] {
        var preferences: [String: Any] = [:]
        for domain in prefDomains[engine] ?? [] {
            if let values = UserDefaults(suiteName: domain)?.dictionaryRepresentation(),
                !values.isEmpty
            {
                preferences[domain] = jsonSafe(values)
            }
        }

        var out: [String: Any] = [
            "preferences": preferences,
            "learned_files": statFiles(learnedFiles[engine] ?? []),
        ]

        if let assets = downloadedAssets[engine] {
            out["downloaded_assets"] = statFiles(assets)
        }

        if engine == "sogou" {
            let models = sogouDownloadedModels()
            let totalBytes = models.values.reduce(0, +)
            out["downloaded_models"] = models
            out["downloaded_model_bytes"] = totalBytes
            out["models_ready"] = totalBytes >= sogouMinModelBytes
            out["sogou_kernel_cache"] = sogouKernelCacheStatus()

            let prefsURL = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent(
                    "Library/Application Support/Sogou/InputMethod/SogouPY/UserPreferences.plist")
            if let data = try? Data(contentsOf: prefsURL),
                let plist = try? PropertyListSerialization.propertyList(
                    from: data, options: [], format: nil),
                let safe = jsonSafe(plist)
            {
                out["sogou_user_preferences"] = safe
            }
        }

        return out
    }

    /// Recursively keep only what JSONSerialization can write.
    private static func jsonSafe(_ value: Any) -> Any? {
        let typeID = CFGetTypeID(value as CFTypeRef)
        if typeID == CFBooleanGetTypeID() { return value as? Bool }
        if typeID == CFNumberGetTypeID() { return value as? NSNumber }
        switch value {
        case let v as String: return v
        case let v as [Any]: return v.compactMap(jsonSafe)
        case let v as [String: Any]:
            var out: [String: Any] = [:]
            for (key, item) in v {
                if let safe = jsonSafe(item) { out[key] = safe }
            }
            return out
        case let v as Data: return "<\(v.count) bytes>"
        case let v as Date: return ISO8601DateFormatter().string(from: v)
        default: return nil
        }
    }
}
