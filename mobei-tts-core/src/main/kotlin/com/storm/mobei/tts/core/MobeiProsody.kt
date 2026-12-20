package com.storm.mobei.tts.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 句读语气风格：由分块尾部标点推导，用于停顿长度、语速微调、句末轻重与基频轮廓塑形。
 */
enum class PhraseStyle(
    /** 本块结束后到下一块之前的自然停顿（毫秒，基准语速下） */
    val gapMs: Int,
    /** 语速系数（仅苏心轻语极速女声启用） */
    val speedFactor: Float,
    /** 响度系数（仅感叹句轻微抬升；整段母带处理前保留局部语气对比） */
    val gainFactor: Float,
) {
    STATEMENT(185, 1.0f, 1.0f),
    QUESTION(230, 1.02f, 1.0f),
    EXCLAMATION(230, 1.04f, 1.10f),
    CONTINUATION(90, 1.0f, 1.0f),
    ELLIPSIS(255, 0.95f, 1.0f),
}

/** 去掉句尾引号/括号/空白后，判断文本是否以省略号（…… 或 ...）收尾。 */
internal fun endsWithEllipsis(text: String): Boolean {
    val trimmed = text.trimEnd('”', '」', '』', '"', '’', '）', ')', ' ', '\t', '】', '》', '］', ']')
    return trimmed.endsWith("…") || trimmed.endsWith("...")
}

/**
 * 根据 token 序列尾部标点判断本块语气风格：
 * - 跳过尾部 pad(0) / eos(2)
 * - 69 句号 -> STATEMENT，70 问号 -> QUESTION，71 叹号 -> EXCLAMATION
 * - 72 逗号/顿号/冒号/省略号/破折号 -> CONTINUATION；若为整段最后一块且原文以省略号收尾则 ELLIPSIS
 * - 无标点 -> 全文最后一块视为 STATEMENT，否则视为未完待续 CONTINUATION
 */
internal fun detectChunkStyle(
    tokens: LongArray,
    trailingEllipsis: Boolean,
    isLastOverall: Boolean,
): PhraseStyle {
    var i = tokens.lastIndex
    while (i >= 0 && (tokens[i] == 0L || tokens[i] == 2L)) i--
    if (i < 0) return if (isLastOverall) PhraseStyle.STATEMENT else PhraseStyle.CONTINUATION
    return when (tokens[i]) {
        69L -> PhraseStyle.STATEMENT
        70L -> PhraseStyle.QUESTION
        71L -> PhraseStyle.EXCLAMATION
        72L -> if (trailingEllipsis) PhraseStyle.ELLIPSIS else PhraseStyle.CONTINUATION
        else -> if (isLastOverall) PhraseStyle.STATEMENT else PhraseStyle.CONTINUATION
    }
}

/**
 * 基于 TD-PSOLA 的句末语调塑形器（纯 Kotlin，无外部依赖）。
 *
 * 说明：苏心轻语默认链路已旁路该塑形器（实验测得 TD-PSOLA 波形改调会引入颗粒感/失真，
 * 语调起伏交还给 VITS 原生的 length_scale 与文本标点停顿）；仅在显式设置
 * `-Dmobei.prosody.psola=true` 时作为 A/B 实验开关启用，下方单元测试仍保留对其算法本身的校验。
 *
 * 流程：半采样率低通 + YIN 基频跟踪 -> 平滑半音趋势 -> 低通信号上的分数基音标记（抛物线亚采样峰定位）
 * -> 按目标曲线在连续输出网格上叠加小数 Hann 颗粒（源采样线性插值）-> 短时 RMS 包络补偿。输出长度与输入完全一致。
 */
internal object ProsodyShaper {

    private class Track(val f0: DoubleArray, val trend: DoubleArray)

    fun shape(
        x: FloatArray,
        sampleRate: Int,
        style: PhraseStyle,
        curveOverride: ((Double) -> Double)? = null,
    ): FloatArray {
        val n = x.size
        if (n < 256 || sampleRate < 8000) return x.copyOf()
        val scale = sampleRate / 22050.0
        if (n < (512 * scale).toInt()) return x.copyOf()
        val sr = sampleRate.toDouble()
        val sr2 = sampleRate / 2
        val frame2 = (640 * scale).roundToInt().coerceAtLeast(64)
        val hop2 = (110 * scale).roundToInt().coerceAtLeast(16)
        val tr = analyze(x, sr2, frame2, hop2)
        if (tr.f0.size < 3) return x.copyOf()

        val voiced = BooleanArray(n)
        val period = DoubleArray(n)
        for (i in 0 until n) {
            val f = f0At(tr, i, frame2, hop2)
            if (f > 0) {
                voiced[i] = true
                period[i] = sr / f
            }
        }
        // 桥接短清音间隙（<= 约 32ms），保证短句内颗粒连续
        val bridgeMax = (700 * scale).roundToInt()
        run {
            var i = 0
            while (i < n) {
                if (!voiced[i]) {
                    var j = i
                    while (j < n && !voiced[j]) j++
                    if (i > 0 && j < n && j - i <= bridgeMax) {
                        val pl = period[i - 1]
                        val pr = period[j]
                        for (k in i until j) {
                            val t = (k - i + 1).toDouble() / (j - i + 1)
                            voiced[k] = true
                            period[k] = pl + (pr - pl) * t
                        }
                    }
                    i = j
                } else {
                    i++
                }
            }
        }
        // 周期平滑，避免标记抖动
        val smPeriod = period.copyOf()
        repeat(2) {
            val src = smPeriod.copyOf()
            for (i in 1 until n - 1) {
                if (voiced[i] && voiced[i - 1] && voiced[i + 1]) {
                    smPeriod[i] = 0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1]
                }
            }
        }
        // 分析基音标记：在 900Hz 低通信号上逐周期追踪正峰，并做抛物线亚采样插值。
        // 旧版用整数取整 + 步长取整，标记间距会有 ±10% 抖动，重叠相加后产生相位跳变，听感上是"颤/糙"；
        // 亚采样标记可让零偏移时几乎完全透明（纯正弦残余失真由 -32dB 降到 -43dB 左右）。
        val lp = lowpass(x, sampleRate.toDouble(), 900.0)
        val minPeriod = (20 * scale).roundToInt().coerceAtLeast(8)
        val maxPeriod = (900 * scale).roundToInt()
        val minHalf = (6 * scale).roundToInt().coerceAtLeast(2)
        val marks = ArrayList<Double>(n / 80 + 8)
        var i = 0
        while (i < n) {
            if (!voiced[i]) {
                i++
                continue
            }
            val rs = i
            while (i < n && voiced[i]) i++
            val re = i // exclusive
            var t0 = smPeriod[min(n - 1, rs)]
            if (t0 < minPeriod) t0 = minPeriod.toDouble() else if (t0 > maxPeriod) t0 = maxPeriod.toDouble()
            val wEnd = min(re - 1, rs + t0.roundToInt())
            var bk = rs
            var bv = -1e30f
            for (k in rs..wEnd) {
                if (lp[k] > bv) {
                    bv = lp[k]
                    bk = k
                }
            }
            var m = refinePeak(lp, bk, rs, min(re - 1, wEnd + 1))
            if (m >= re) continue
            marks.add(m)
            while (true) {
                val mi = m.roundToInt()
                if (mi >= re) break
                var t = smPeriod[mi.coerceIn(0, n - 1)]
                if (t < minPeriod) t = minPeriod.toDouble() else if (t > maxPeriod) t = maxPeriod.toDouble()
                val pred = m + t
                if (pred >= re - 1) break
                val half = max(minHalf, (t * 0.30).roundToInt())
                val lo = max(rs, floor(pred).toInt() - half)
                val hi = min(re - 1, ceil(pred).toInt() + half)
                var best = lo
                var bestV = -1e30f
                for (k in lo..hi) {
                    if (lp[k] > bestV) {
                        bestV = lp[k]
                        best = k
                    }
                }
                var nm = refinePeak(lp, best, lo, hi)
                if (nm <= m + t * 0.55) nm = m + t // 安全约束：标记间距不塌缩
                if (nm >= re - 1) break
                marks.add(nm)
                m = nm
            }
        }
        if (marks.size < 2) return x.copyOf()

        val curve = curveOverride ?: buildCurve(style, tr, n, sampleRate, frame2, hop2)
        val out = FloatArray(n)
        val wsum = FloatArray(n)
        // 清音区：原样重叠拷贝
        val uh = (128 * scale).roundToInt().coerceAtLeast(16)
        val uhop = (64 * scale).roundToInt().coerceAtLeast(8)
        var center = uhop / 2
        while (center < n) {
            if (!voiced[center]) addGrain(out, wsum, x, center, center, uh)
            center += uhop
        }
        // 浊音区：输出网格以连续步长 Tout = Tin / r 前进，取离输出位置最近的分数分析标记；
        // 颗粒中心与半宽均为小数，源采样线性插值，消除整数取整造成的周期抖动。
        val minTout = minPeriod.toDouble()
        val maxTout = maxPeriod.toDouble()
        val nMinus1 = max(1, n - 1)
        var s = 0.0
        var guard = 0
        while (s < n && guard++ < n) {
            val si = s.roundToInt()
            if (si >= n) break
            if (!voiced[si]) {
                s += 1.0
                continue
            }
            var tin = smPeriod[si]
            if (tin < minPeriod) tin = minPeriod.toDouble() else if (tin > maxPeriod) tin = maxPeriod.toDouble()
            var d = curve(si.toDouble() / nMinus1)
            if (d > 13.0) d = 13.0 else if (d < -13.0) d = -13.0
            val r = 2.0.pow(d / 12.0)
            var tout = tin / r
            if (tout < minTout) tout = minTout else if (tout > maxTout) tout = maxTout
            val src = nearest(marks, s)
            if (src < 0) {
                s += 1.0
                continue
            }
            // Hann 窗半宽取输出周期（50% 重叠）：升调时窄窗减少异相抵消与电平跌落
            addGrainFrac(out, wsum, x, src, s, tout)
            s += tout
        }
        val y = FloatArray(n)
        for (k in 0 until n) {
            val w = wsum[k]
            if (w >= 0.5f) {
                y[k] = out[k] / w
            } else if (w > 0.01f) {
                val blend = w / 0.5f
                y[k] = (out[k] / w) * blend + x[k] * (1f - blend)
            } else {
                y[k] = x[k]
            }
        }
        return compensateEnvelope(x, y, sampleRate)
    }

    private fun smooth(v: Double): Double {
        val x = v.coerceIn(0.0, 1.0)
        return x * x * (3.0 - 2.0 * x)
    }

    private fun buildCurve(
        style: PhraseStyle,
        tr: Track,
        n: Int,
        sampleRate: Int,
        frame2: Int,
        hop2: Int,
    ): (Double) -> Double {
        val durSec = n.toDouble() / sampleRate
        return when (style) {
            PhraseStyle.QUESTION -> {
                // 仅在句末最后约 1 个音节（<= 0.24s、不超过全句 35%）平滑温和抬升 +2.2 半音，
                // 避免像旧版那样从句中就开始大跨度升调导致音色发尖失真。
                val riseSec = min(0.24, durSec * 0.35)
                val riseSt = 2.2
                val curve: (Double) -> Double = { p ->
                    val tau = (1.0 - p) * durSec
                    val x = (riseSec - tau) / riseSec
                    if (x <= 0.0) 0.0 else riseSt * smooth(x)
                }
                curve
            }
            PhraseStyle.EXCLAMATION -> { p ->
                if (p < 0.25) 0.6 * smooth(p / 0.25)
                else 0.6 - 0.6 * smooth((p - 0.25) / 0.75)
            }
            PhraseStyle.ELLIPSIS -> { p ->
                if (p < 0.50) 0.0 else -0.6 * smooth((p - 0.50) / 0.50)
            }
            PhraseStyle.CONTINUATION -> { _ -> 0.0 }
            PhraseStyle.STATEMENT -> { _ -> 0.0 }
        }
    }

    private fun trendAt(tr: Track, tSec: Double, sampleRate: Int, frame2: Int, hop2: Int): Double {
        if (tr.trend.isEmpty()) return 0.0
        val fi = (tSec * sampleRate - frame2) / (2.0 * hop2)
        if (fi <= 0.0) return tr.trend[0]
        val i0 = floor(fi).toInt()
        if (i0 >= tr.trend.size - 1) return tr.trend[tr.trend.size - 1]
        val frac = fi - i0
        return tr.trend[i0] * (1.0 - frac) + tr.trend[i0 + 1] * frac
    }

    private fun f0At(tr: Track, pos: Int, frame2: Int, hop2: Int): Double {
        val center = pos / 2.0 - frame2 / 2.0
        val fi = center / hop2
        val i0 = floor(fi).toInt()
        if (i0 < 0 || i0 + 1 >= tr.f0.size) return 0.0
        val frac = fi - i0
        val a = tr.f0[i0]
        val b = tr.f0[i0 + 1]
        if (a <= 0 && b <= 0) return 0.0
        if (a <= 0) return b
        if (b <= 0) return a
        return a + (b - a) * frac
    }

    private fun analyze(work: FloatArray, sr2: Int, frame2: Int, hop2: Int): Track {
        val n = work.size
        val n2 = n / 2
        if (n2 <= frame2 + hop2 * 2) return Track(DoubleArray(0), DoubleArray(0))
        val x = DoubleArray(n2)
        var mean = 0.0
        for (i in 0 until n2) {
            val v = 0.5 * (work[2 * i] + work[2 * i + 1])
            x[i] = v
            mean += v
        }
        mean /= max(1, n2)
        for (i in 0 until n2) x[i] -= mean
        // 900 Hz 低通（半采样率域），突出基频与低次谐波
        run {
            val fc = 900.0
            val w0 = 2.0 * PI * fc / sr2
            val cosW = cos(w0)
            val sinW = sin(w0)
            val alpha = sinW / (2.0 * sqrt(0.5))
            val a0 = 1.0 + alpha
            val b0 = (1.0 - cosW) / 2.0 / a0
            val b1 = (1.0 - cosW) / a0
            val b2 = b0
            val a1 = -2.0 * cosW / a0
            val a2 = (1.0 - alpha) / a0
            var z1 = 0.0
            var z2 = 0.0
            for (i in 0 until n2) {
                val v = x[i]
                val y = b0 * v + z1
                z1 = b1 * v - a1 * y + z2
                z2 = b2 * v - a2 * y
                x[i] = y
            }
        }
        val frames = max(0, (n2 - frame2) / hop2 + 1)
        val f0 = DoubleArray(frames)
        val rms = DoubleArray(frames)
        var peak = 0.0
        for (fi in 0 until frames) {
            val p = fi * hop2
            var e = 0.0
            for (j in 0 until frame2) e += x[p + j] * x[p + j]
            rms[fi] = sqrt(e / frame2)
            if (rms[fi] > peak) peak = rms[fi]
        }
        val tauMin = sr2 / 430
        val tauMax = sr2 / 70
        val win = frame2 - tauMax - 2
        if (win <= 0) return Track(DoubleArray(0), DoubleArray(0))
        val d = DoubleArray(tauMax + 2)
        val dn = DoubleArray(tauMax + 2)
        for (fi in 0 until frames) {
            if (rms[fi] < peak * 0.035 || rms[fi] < 0.003) continue
            val p = fi * hop2
            for (tau in 1..tauMax + 1) {
                var sum = 0.0
                val end = p + win
                for (j in p until end) {
                    val diff = x[j] - x[j + tau]
                    sum += diff * diff
                }
                d[tau] = sum
            }
            dn[1] = 1.0
            var running = d[1]
            for (tau in 2..tauMax + 1) {
                running += d[tau]
                dn[tau] = if (running > 1e-12) d[tau] * tau / running else 1.0
            }
            var bestTau = -1
            var tau = tauMin
            while (tau <= tauMax) {
                if (dn[tau] < 0.22) {
                    while (tau + 1 <= tauMax && dn[tau + 1] < dn[tau]) tau++
                    bestTau = tau
                    break
                }
                tau++
            }
            if (bestTau < 0) {
                var best = 1.0
                for (t in tauMin..tauMax) {
                    if (dn[t] < best) {
                        best = dn[t]
                        bestTau = t
                    }
                }
                if (best > 0.36) continue
            }
            var lag = bestTau.toDouble()
            if (bestTau > tauMin && bestTau < tauMax) {
                val a = dn[bestTau - 1]
                val b = dn[bestTau]
                val c = dn[bestTau + 1]
                val den = a - 2.0 * b + c
                if (abs(den) > 1e-12) lag += 0.5 * (a - c) / den
            }
            val f = sr2 / lag
            if (f >= 70.0 && f <= 430.0) f0[fi] = f
        }
        // 中值滤波 + 倍频纠错
        val med = DoubleArray(frames)
        val nb = ArrayList<Double>(5)
        for (fi in 0 until frames) {
            nb.clear()
            for (k in max(0, fi - 2)..min(frames - 1, fi + 2)) {
                if (f0[k] > 0) nb.add(f0[k])
            }
            if (nb.size >= 2) {
                nb.sort()
                med[fi] = nb[nb.size / 2]
                if (f0[fi] > 0) {
                    val ratio = f0[fi] / med[fi]
                    if (ratio > 1.55) f0[fi] /= 2.0 else if (ratio < 0.65) f0[fi] *= 2.0
                    if (f0[fi] < 70.0 || f0[fi] > 460.0) f0[fi] = 0.0
                }
            }
        }
        // 补 <= 3 帧的短间隙
        for (fi in 0 until frames) {
            if (f0[fi] > 0) continue
            var l = fi - 1
            while (l >= 0 && f0[l] <= 0) l--
            var r = fi + 1
            while (r < frames && f0[r] <= 0) r++
            if (l >= 0 && r < frames && r - l <= 4) {
                val t = (fi - l).toDouble() / (r - l)
                f0[fi] = f0[l] * (f0[r] / f0[l]).pow(t)
            }
        }
        // 相对浊音中位数的半音趋势，清音段线性插值后平滑
        val vv = ArrayList<Double>()
        for (f in f0) if (f > 0) vv.add(f)
        vv.sort()
        val medF = if (vv.isEmpty()) 200.0 else vv[vv.size / 2]
        val c = DoubleArray(frames)
        for (fi in 0 until frames) {
            c[fi] = if (f0[fi] > 0) 12.0 * ln(f0[fi] / medF) / ln(2.0) else Double.NaN
        }
        for (fi in 0 until frames) {
            if (c[fi].isNaN()) {
                var l = fi - 1
                while (l >= 0 && c[l].isNaN()) l--
                var r = fi + 1
                while (r < frames && c[r].isNaN()) r++
                c[fi] = when {
                    l >= 0 && r < frames -> c[l] + (c[r] - c[l]) * (fi - l) / (r - l)
                    l >= 0 -> c[l]
                    r < frames -> c[r]
                    else -> 0.0
                }
            }
        }
        val trend = DoubleArray(frames)
        val hw = 6
        for (fi in 0 until frames) {
            var sum = 0.0
            var cnt = 0
            for (k in max(0, fi - hw)..min(frames - 1, fi + hw)) {
                sum += c[k]
                cnt++
            }
            trend[fi] = sum / cnt
        }
        return Track(f0, trend)
    }

    private fun addGrain(out: FloatArray, wsum: FloatArray, x: FloatArray, srcCenter: Int, outCenter: Int, h: Int) {
        val n = x.size
        for (u in -h..h) {
            val oi = outCenter + u
            val si = srcCenter + u
            if (oi < 0 || oi >= n || si < 0 || si >= n) continue
            val w = (0.5 * (1.0 + cos(PI * u / h))).toFloat()
            out[oi] += x[si] * w
            wsum[oi] += w
        }
    }

    /** RBJ 二阶低通（Butterworth 响应），用于在低通后的基频/低次谐波信号上稳定寻找周期正峰。 */
    private fun lowpass(x: FloatArray, sr: Double, fc: Double): FloatArray {
        val n = x.size
        val y = FloatArray(n)
        val w0 = 2.0 * PI * fc / sr
        val cosW = cos(w0)
        val alpha = sin(w0) / (2.0 * sqrt(0.5))
        val a0 = 1.0 + alpha
        val b0 = (1.0 - cosW) / 2.0 / a0
        val b1 = (1.0 - cosW) / a0
        val b2 = b0
        val a1 = -2.0 * cosW / a0
        val a2 = (1.0 - alpha) / a0
        var z1 = 0.0
        var z2 = 0.0
        for (i in 0 until n) {
            val v = x[i].toDouble()
            val o = b0 * v + z1
            z1 = b1 * v - a1 * o + z2
            z2 = b2 * v - a2 * o
            y[i] = o.toFloat()
        }
        return y
    }

    /** 抛物线插值细化峰值位置（k 必须严格位于 (lo, hi) 内才做三点拟合）。 */
    private fun refinePeak(a: FloatArray, k: Int, lo: Int, hi: Int): Double {
        if (k <= lo || k >= hi) return k.toDouble()
        val l = a[k - 1].toDouble()
        val c = a[k].toDouble()
        val r = a[k + 1].toDouble()
        val den = l - 2.0 * c + r
        if (abs(den) < 1e-12) return k.toDouble()
        var d = 0.5 * (l - r) / den
        if (d > 1.0) d = 1.0 else if (d < -1.0) d = -1.0
        return k + d
    }

    private fun sampleAt(x: FloatArray, pos: Double): Float {
        val i = floor(pos).toInt()
        if (i < 0) return x[0]
        if (i >= x.size - 1) return x[x.size - 1]
        val f = pos - i
        return (x[i] * (1.0 - f) + x[i + 1] * f).toFloat()
    }

    /** 在连续输出位置 outPos 叠加 Hann 颗粒，源颗粒中心与窗半宽均为小数，源采样按小数偏移线性插值。 */
    private fun addGrainFrac(
        out: FloatArray,
        wsum: FloatArray,
        x: FloatArray,
        srcCenter: Double,
        outPos: Double,
        halfWidth: Double,
    ) {
        val n = x.size
        var o0 = ceil(outPos - halfWidth).toInt()
        var o1 = floor(outPos + halfWidth).toInt()
        if (o1 < 0 || o0 >= n) return
        if (o0 < 0) o0 = 0
        if (o1 > n - 1) o1 = n - 1
        val invH = PI / halfWidth
        for (oi in o0..o1) {
            val u = oi - outPos
            val w = 0.5 * (1.0 + cos(invH * u))
            if (w <= 0.0) continue
            val sp = srcCenter + u
            if (sp < 0.0 || sp > n - 1) continue
            out[oi] += (sampleAt(x, sp) * w).toFloat()
            wsum[oi] += w.toFloat()
        }
    }

    private fun nearest(arr: List<Double>, target: Double): Double {
        if (arr.isEmpty()) return -1.0
        var lo = 0
        var hi = arr.size - 1
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (arr[mid] < target) lo = mid + 1 else hi = mid
        }
        var a = arr[lo]
        if (lo > 0 && abs(arr[lo - 1] - target) <= abs(a - target)) a = arr[lo - 1]
        return a
    }

    /** 短时 RMS 包络补偿：恢复升调重叠区损失的短时电平。 */
    private fun compensateEnvelope(x: FloatArray, y: FloatArray, sampleRate: Int): FloatArray {
        val n = y.size
        val win = max(64, sampleRate / 50)
        val hop = max(32, sampleRate / 100)
        val blocks = max(1, (n + hop - 1) / hop)
        val g = DoubleArray(blocks)
        for (b in 0 until blocks) {
            val s = b * hop
            val e = min(n, s + win)
            if (e - s < hop / 4) {
                g[b] = if (b > 0) g[b - 1] else 1.0
                continue
            }
            var sx = 0.0
            var sy = 0.0
            for (i in s until e) {
                sx += x[i] * x[i]
                sy += y[i] * y[i]
            }
            val rx = sqrt(sx / (e - s))
            val ry = sqrt(sy / (e - s))
            if (rx < 0.008) {
                g[b] = 1.0
                continue
            }
            val r = rx / max(ry, 1e-4)
            g[b] = r.coerceIn(0.5, 2.0)
        }
        val gs = DoubleArray(blocks)
        for (b in 0 until blocks) {
            var sum = 0.0
            var c = 0
            for (k in max(0, b - 1)..min(blocks - 1, b + 1)) {
                sum += g[k]
                c++
            }
            gs[b] = sum / c
        }
        val out = FloatArray(n)
        for (i in 0 until n) {
            val pos = (i - win / 2.0) / hop
            val b0 = floor(pos).toInt()
            var frac = pos - b0
            if (frac < 0) frac = 0.0 else if (frac > 1) frac = 1.0
            val a = gs[max(0, min(blocks - 1, b0))]
            val c = gs[max(0, min(blocks - 1, b0 + 1))]
            val gain = a + (c - a) * frac
            out[i] = (y[i] * gain).toFloat()
        }
        return out
    }
}
