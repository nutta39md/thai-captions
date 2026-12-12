// The network's forward pass over a backend (the CPU or WebGPU), as the
// Python package's infer.py runs a whole clip: the frame net, the
// syllable cuts, then each syllable read into a few character places.
// stream.ts runs the same parts a chunk at a time.
/** A transformer block over x. With past (the q, k, v rows of earlier
 * frames), x's rows also read past's keys, each from lo[r] on; then
 * x's own q, k, v rows are returned beside the output, unfreed. */
export function block(b, x, layer, past, lo) {
    const y = b.norm(x, layer.n1);
    const qkv = b.linear(y, layer.qkv);
    const keys = past ? b.join([[past, 0, past.rows], [qkv, 0, qkv.rows]]) : qkv;
    const a = b.attention(keys, layer.heads, past?.rows ?? 0, lo);
    const x2 = b.linear(a, layer.o, false, x);
    const y2 = b.norm(x2, layer.n2);
    const f = b.linear(y2, layer.f1, true);
    const out = b.linear(f, layer.f2, false, x2);
    b.free(y, a, y2, f);
    if (past)
        b.free(keys);
    return { out, qkv };
}
function blocks(b, x, layers) {
    for (const layer of layers) {
        const { out, qkv } = block(b, x, layer);
        b.free(x, qkv);
        x = out;
    }
    return x;
}
/** A clip's mel rows (n of them sound) -> each place's character logits,
 * the syllable it is in, and each syllable's frames; null when the clip
 * holds fewer than two rows of sound. */
export async function places(b, w, mel, rows, n) {
    if (n < 2)
        return null;
    const olen = Math.floor((n - 1) / 2) + 1;
    // The frame net. Frames from olen on never reach an earlier frame:
    // the convolutions see them zeroed, the position convolution looks
    // back only, and attention leaves them out.
    const fr = b.front(mel, rows, olen, w.c1, w.c2);
    const p0 = b.linear(fr, w.proj);
    const p1 = b.convGelu(p0, w.pos, w.pos.size - 1);
    b.free(fr, p0);
    const hb = blocks(b, p1, w.fblocks);
    const h = b.norm(hb, w.fnorm);
    b.free(hb);
    // A syllable ends where the whole clip's logit is above 0.
    const cut = await cuts(b, w, h);
    const ends = [];
    for (let t = 0; t < olen; t++)
        if (cut[t * 2] > 0)
            ends.push(t);
    if (!ends.length)
        ends.push(olen - 1);
    const k = ends.length;
    const spans = ends.map((e, j) => [j ? ends[j - 1] + 1 : 0, j < k - 1 ? e + 1 : olen]);
    const read = await syllables(b, w, h, spans);
    b.free(h);
    return { ...read, spans };
}
/** The cut's two logits for each frame of h, read beside the next one's
 * (zeros after the last): [rows][2], the first for a whole clip, the
 * second for a stream. */
export async function cuts(b, w, h) {
    let c = b.pairs(h);
    w.cut.forEach((layer, i) => {
        const next = b.linear(c, layer, i < w.cut.length - 1);
        b.free(c);
        c = next;
    });
    const out = await b.download(c);
    b.free(c);
    return out;
}
/** Frame states h and the syllables' frames (rows of h) -> each place's
 * character logits and the syllable it is in. */
export async function syllables(b, w, h, spans) {
    const { db, up, upmax, nch } = w.config;
    const k = spans.length;
    const frames = spans.map(([f0, f1]) => f1 - f0);
    const dur = new Float32Array(k * db);
    frames.forEach((nf, j) => dur.set(w.dur.subarray(Math.min(nf, 63) * db, (Math.min(nf, 63) + 1) * db), j * db));
    // Each syllable is read into up + 2 per 12 frames places, upmax at most.
    const count = frames.map((nf) => Math.min(up + 2 * Math.floor(nf / 12), upmax));
    const total = count.reduce((a, v) => a + v, 0);
    const slot = new Int32Array(total);
    const place = new Int32Array(total);
    let at = 0;
    count.forEach((nc, j) => {
        for (let r = 0; r < nc; r++, at++) {
            slot[at] = j;
            place[at] = r;
        }
    });
    // The syllable net: each syllable's frames pooled by nq softmax
    // queries, plus the embedding of its length.
    const wq = b.linear(h, w.q);
    const pooled = b.pool(h, wq, spans);
    b.free(wq);
    const du = b.upload(dur, k, db);
    const z0 = b.linear(pooled, w.toB, false, du);
    b.free(pooled, du);
    const z1 = b.convGelu(z0, w.bpos, (w.bpos.size - 1) / 2);
    b.free(z0);
    const zb = blocks(b, z1, w.bblocks);
    const zn = b.norm(zb, w.bnorm);
    const zp = b.linear(zn, w.cproj);
    b.free(zb, zn);
    // The character net over every place.
    const pl = b.expand(zp, slot, place, w.rep);
    b.free(zp);
    const pb = blocks(b, pl, w.cblocks);
    const pn = b.norm(pb, w.cnorm);
    const lg = b.linear(pn, w.ch);
    b.free(pb, pn);
    const logits = await b.download(lg);
    b.free(lg);
    if (logits.length !== total * (nch + 1))
        throw new Error("The character head gave the wrong shape");
    return { logits, slot };
}
