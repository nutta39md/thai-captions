// Paxa PoopeyASR in the browser: speech to text for Thai, English and
// the two mixed, on the visitor's device. The model runs in a worker on
// WebGPU where the browser has it, else on the CPU in WebAssembly.
import { fetchModel, MODEL_URL } from "./fetch.js";
import { microphone } from "./microphone.js";
export { cues, toSrt, toVtt, words } from "./subtitles.js";
export { MODEL_URL };
/** The credit the weights' licence (CC BY-SA 4.0) asks of an app that
 * uses them. */
export const ATTRIBUTION = "Paxa PoopeyASR by Paxa Labs (https://paxalabs.com/models/paxa-poopeyasr), CC BY-SA 4.0";
const SR = 16000;
/** An audio or video file's sound as 16 kHz mono samples, its channels
 * averaged: what the recognizer reads. */
export async function decodeAudio(audio) {
    // decodeAudioData takes the buffer over, so it gets its own copy
    const data = audio instanceof Blob ? await audio.arrayBuffer() : audio.slice(0);
    const buf = await new OfflineAudioContext(1, 1, SR).decodeAudioData(data);
    const out = new Float32Array(buf.length);
    for (let c = 0; c < buf.numberOfChannels; c++) {
        const ch = buf.getChannelData(c);
        for (let i = 0; i < out.length; i++)
            out[i] += ch[i];
    }
    if (buf.numberOfChannels > 1)
        for (let i = 0; i < out.length; i++)
            out[i] /= buf.numberOfChannels;
    return out;
}
class Failure extends Error {
    constructor(m) {
        super(m.message);
        this.name = m.name;
    }
}
/** The model, loaded in a worker. */
export class Recognizer {
    worker;
    device;
    next = 0;
    waiting = new Map();
    stopped = null;
    /** @internal */
    constructor(worker, 
    /** Where the model runs: "webgpu" or "cpu". */
    device) {
        this.worker = worker;
        this.device = device;
        worker.addEventListener("message", ({ data }) => {
            if (!("id" in data) || data.id === undefined)
                return;
            const job = this.waiting.get(data.id);
            if (!job)
                return;
            if (data.type === "progress")
                return job.onProgress?.(data.done, data.total);
            this.waiting.delete(data.id);
            if (data.type === "result")
                job.resolve(data.transcript);
            else if (data.type === "error")
                job.reject(new Failure(data));
        });
        // The worker failed outside a transcription: none waiting will hear back.
        worker.addEventListener("error", (e) => this.stop(new Error(e.message || "The model's worker stopped")));
    }
    /** An audio or video file, or 16 kHz mono samples -> the transcript,
     * each word and syllable with its start and end in seconds. Recordings
     * longer than 30 seconds are cut at pauses and read piece by piece;
     * onProgress hears of each piece. */
    async transcribe(audio, options = {}) {
        const { signal, boost, boostScore, onProgress } = options;
        signal?.throwIfAborted();
        const wav = audio instanceof Float32Array ? audio.slice() : await decodeAudio(audio);
        signal?.throwIfAborted();
        const t = await this.ask({ type: "transcribe", id: this.next++, wav, boost, boostScore }, [wav.buffer], signal, onProgress);
        return t;
    }
    /** A live stream: feed() it 16 kHz mono samples as they come, for the
     * transcript made final so far (the same object until its text
     * changes; text is final 640 to 1,280 ms after it is spoken), and
     * finish() for all of it. boost as for transcribe: a boost word may
     * replace what was heard once the stream has heard it whole. */
    stream({ boost, boostScore } = {}) {
        const stream = this.next++;
        this.post({ type: "open", stream, boost, boostScore });
        let last = { text: "", words: [], syllables: [] };
        const ask = async (m, transfer) => (last = (await this.ask(m, transfer)) ?? last);
        return {
            feed: (samples) => {
                const wav = samples.slice();
                return ask({ type: "feed", id: this.next++, stream, wav }, [wav.buffer]);
            },
            finish: () => ask({ type: "finish", id: this.next++, stream }),
            close: () => this.post({ type: "close", stream }),
        };
    }
    /** Live transcription from the microphone (or `media`): onResult hears
     * the transcript as it is made final, and stop() ends the listening
     * and resolves to the whole transcript. Call it from the click that
     * asks for it: browsers let a page start sound only then. */
    async listen({ media, onResult, onError, ...options } = {}) {
        if (this.stopped)
            throw this.stopped;
        const context = new AudioContext();
        let own;
        let mic;
        let live;
        let failure;
        let released;
        const release = () => (released ??= mic().then(() => own?.getTracks().forEach((track) => track.stop())));
        const fail = (error) => {
            if (failure)
                return;
            failure = { error };
            onError?.(error);
            if (mic)
                void release();
        };
        let shown;
        try {
            own = media ? undefined : await navigator.mediaDevices.getUserMedia({ audio: true });
            const sound = (media ?? own);
            live = this.stream(options);
            mic = await microphone(context, sound, (wav) => {
                if (failure)
                    return;
                live.feed(wav).then((t) => {
                    if (t !== shown)
                        onResult?.((shown = t));
                }, fail);
            });
            for (const track of sound.getAudioTracks()) {
                track.addEventListener("ended", () => fail(new DOMException("The microphone stopped", "NotReadableError")));
            }
            if (failure)
                void release();
        }
        catch (e) {
            live?.close();
            own?.getTracks().forEach((track) => track.stop());
            await context.close();
            throw e;
        }
        return {
            stop: async () => {
                await release();
                if (failure) {
                    live.close();
                    throw failure.error;
                }
                return live.finish();
            },
        };
    }
    /** Stops the worker and frees the model's memory. */
    dispose() {
        this.stop(new DOMException("The recognizer was disposed", "AbortError"));
    }
    stop(e) {
        this.stopped ??= e;
        this.worker.terminate();
        for (const job of this.waiting.values())
            job.reject(e);
        this.waiting.clear();
    }
    /** Posts m and waits for its answer; signal cancels it. */
    ask(m, transfer, signal, onProgress) {
        if (this.stopped)
            return Promise.reject(this.stopped);
        return new Promise((resolve, reject) => {
            const abort = () => {
                if (!this.waiting.delete(m.id))
                    return;
                this.post({ type: "cancel", id: m.id });
                reject(signal.reason);
            };
            const settle = (then) => (v) => {
                signal?.removeEventListener("abort", abort);
                then(v);
            };
            this.waiting.set(m.id, { resolve: settle(resolve), reject: settle(reject), onProgress });
            signal?.addEventListener("abort", abort, { once: true });
            this.post(m, transfer);
        });
    }
    post(m, transfer = []) {
        this.worker.postMessage(m, transfer);
    }
}
/** Downloads the model (or reads it from the browser's cache) and starts
 * it in a worker. */
export async function load({ url, device, onProgress } = {}) {
    // Fetched and kept by the page, not the worker: a WebKit worker's
    // Cache Storage has been seen to end with the worker.
    const { config, file } = await fetchModel(url, onProgress);
    const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module", name: "poopeyasr" });
    return new Promise((resolve, reject) => {
        const failed = (e) => {
            worker.terminate();
            reject(new Error(e.message || "The model's worker could not start"));
        };
        const listen = ({ data }) => {
            if (data.type === "ready" || (data.type === "error" && data.id === undefined)) {
                worker.removeEventListener("message", listen);
                worker.removeEventListener("error", failed);
                if (data.type === "ready")
                    resolve(new Recognizer(worker, data.device));
                else {
                    worker.terminate();
                    reject(new Failure(data));
                }
            }
        };
        worker.addEventListener("message", listen);
        worker.addEventListener("error", failed);
        worker.postMessage({ type: "load", config, file, device }, [file]);
    });
}
