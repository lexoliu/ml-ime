import Foundation

/// Splits long pinyin strings at valid Mandarin syllable boundaries so engines
/// with fixed composition-buffer caps (Sogou/Baidu at 64 bytes, Apple around
/// 101 bytes) are never forced to commit mid-syllable.
enum PinyinChunker {
    /// Canonical Mandarin syllables matching `crates/ime-pinyin/data/syllables.txt`.
    private static let syllables: Set<String> = [
        "a", "ai", "an", "ang", "ao",
        "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biang", "biao", "bie", "bin", "bing", "bo", "bong", "bu",
        "ca", "cai", "can", "cang", "cao", "ce", "cei", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
        "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "din", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
        "e", "ei", "en", "eng", "er",
        "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
        "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
        "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hm", "hng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
        "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
        "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
        "la", "lai", "lan", "lang", "lao", "le", "lei", "len", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
        "m", "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
        "n", "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ng", "ni", "nia", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve",
        "o", "ou",
        "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
        "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
        "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
        "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
        "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
        "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wong", "wu",
        "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
        "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
        "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
    ]

    private static let twoLetterInitials: Set<String> = ["zh", "ch", "sh"]

    /// Segment a pinyin string into syllable/initial tokens whose exact
    /// concatenation equals `pinyin`. Uses DP minimizing fallback penalties
    /// first and token count second, honoring apostrophe boundaries.
    static func segment(_ pinyin: String) -> [String] {
        let chars = Array(pinyin)
        let n = chars.count
        if n == 0 { return [] }

        // Cost tuple encoded as Int: penalty * 10_000 + tokenCount.
        // Full syllable: penalty 0; 2-letter initial (zh/ch/sh): penalty 5;
        // single character (initial/apostrophe/other): penalty 10.
        let inf = Int.max / 4
        var dp = Array(repeating: inf, count: n + 1)
        var prev = Array(repeating: 0, count: n + 1)
        dp[0] = 0

        for i in 0..<n {
            guard dp[i] < inf else { continue }
            let maxLen = min(6, n - i)
            for len in 1...maxLen {
                let slice = String(chars[i..<(i + len)])
                let lower = slice.lowercased()
                let stepPenalty: Int
                if len == 1 && chars[i] == "'" {
                    stepPenalty = 0
                } else if syllables.contains(lower) {
                    stepPenalty = 0
                } else if len == 2 && twoLetterInitials.contains(lower) {
                    stepPenalty = 5
                } else if len == 1 {
                    stepPenalty = 10
                } else {
                    continue
                }
                // Penalize splitting right before a lone vowel when a full
                // syllable could span across it.
                let cand = dp[i] + stepPenalty * 10_000 + 1
                if cand < dp[i + len] {
                    dp[i + len] = cand
                    prev[i + len] = i
                }
            }
        }

        var tokens: [String] = []
        var idx = n
        while idx > 0 {
            let start = prev[idx]
            tokens.append(String(chars[start..<idx]))
            idx = start
        }
        tokens.reverse()
        // Attach any leading apostrophe separator to the preceding token so a
        // chunk never starts with a stray apostrophe.
        var merged: [String] = []
        for token in tokens {
            if token == "'", let last = merged.last {
                merged[merged.count - 1] = last + token
            } else {
                merged.append(token)
            }
        }
        precondition(merged.joined() == pinyin, "PinyinChunker.segment lost characters")
        return merged
    }

    /// Split `pinyin` into balanced chunks of at most `maxChunkKeys` ASCII
    /// characters along valid syllable boundaries. When `maxChunkKeys <= 0`
    /// or `pinyin.count <= maxChunkKeys`, returns `[pinyin]` unchanged.
    static func split(_ pinyin: String, maxChunkKeys: Int) -> [String] {
        guard maxChunkKeys > 0, pinyin.count > maxChunkKeys else {
            return [pinyin]
        }
        let tokens = segment(pinyin)
        let total = pinyin.count
        let minChunks = (total + maxChunkKeys - 1) / maxChunkKeys
        let targetLen = (total + minChunks - 1) / minChunks

        var chunks: [String] = []
        var current = ""
        var remaining = total

        for (idx, token) in tokens.enumerated() {
            let wouldExceedHardCap = !current.isEmpty && (current.count + token.count > maxChunkKeys)
            let chunksLeft = max(1, minChunks - chunks.count)
            let idealLimit = min(maxChunkKeys, max(targetLen, (remaining + chunksLeft - 1) / chunksLeft))
            let wouldExceedBalanced =
                !current.isEmpty
                && chunks.count + 1 < minChunks
                && current.count >= idealLimit
                && remaining - current.count <= (minChunks - chunks.count - 1) * maxChunkKeys

            if wouldExceedHardCap || wouldExceedBalanced {
                chunks.append(current)
                remaining -= current.count
                current = token
            } else {
                current += token
            }
            if idx == tokens.count - 1 && !current.isEmpty {
                chunks.append(current)
            }
        }

        precondition(chunks.joined() == pinyin, "PinyinChunker.split lost characters")
        return chunks
    }
}
