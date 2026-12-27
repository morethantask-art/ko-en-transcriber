// Whisper 전사 워커: 한국어/영어 자동 감지 후 전사
import {
  AutoProcessor,
  AutoTokenizer,
  WhisperForConditionalGeneration,
  LogitsProcessor,
  LogitsProcessorList,
  env,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6';

env.allowLocalModels = false;
// 페이지가 cross-origin isolated면(서비스 워커가 헤더를 붙여 줌) CPU 전사를 여러 스레드로 돌린다.
// 실시간·정밀 워커 두 개가 같이 돌 수 있어서 워커마다 코어의 절반, 최대 8개 (24코어 PC에서 4개보다 빨랐고 12개는 오히려 느렸다).
if (self.crossOriginIsolated) {
  env.backends.onnx.wasm.numThreads = Math.max(1, Math.min(8, Math.floor((navigator.hardwareConcurrency || 4) / 2)));
}

let model = null;
let processor = null;
let tokenizer = null;
let tok = null; // 특수 토큰 id 모음

// 첫 디코딩 단계에서 언어 토큰을 ko/en 중 하나로 제한하고,
// 이어서 <|transcribe|><|notimestamps|>를 강제한다.
// 그러면 인코더를 한 번만 돌리면서 언어 감지와 전사를 같이 할 수 있다.
// offset: 앞에 붙인 힌트(<|startofprev|> + 고친 말 목록) 길이. 그 뒤부터 sot·언어·작업 순서로 센다.
class LanguageForcer extends LogitsProcessor {
  constructor(langIds, taskId, noTsId, offset = 0) {
    super();
    this.langIds = langIds;
    this.taskId = taskId;
    this.noTsId = noTsId;
    this.offset = offset;
  }
  _call(input_ids, logits) {
    for (let i = 0; i < input_ids.length; ++i) {
      const len = input_ids[i].length - this.offset;
      const d = /** @type {Float32Array} */ (logits[i].data);
      if (len === 1) {
        const keep = this.langIds.map((id) => d[id]);
        d.fill(-Infinity);
        this.langIds.forEach((id, k) => (d[id] = keep[k]));
      } else if (len === 2) {
        d.fill(-Infinity);
        d[this.taskId] = 0;
      } else if (len === 3 && this.noTsId != null) {
        d.fill(-Infinity);
        d[this.noTsId] = 0;
      }
    }
    return logits;
  }
}

async function hasWebGPU() {
  try {
    return !!(navigator.gpu && (await navigator.gpu.requestAdapter()));
  } catch {
    return false;
  }
}

// 주의: 인코더를 fp16으로 돌리면 결과가 깨진다(테스트로 확인). 항상 fp32 사용.
function dtypeFor(modelId, device) {
  if (device === 'wasm') return { encoder_model: 'q8', decoder_model_merged: 'q8' };
  return SMALL_GPU_DTYPE && modelId.endsWith('small')
    ? SMALL_GPU_DTYPE
    : { encoder_model: 'fp32', decoder_model_merged: 'q4' };
}
// small은 fp32 인코더면 약 590MB라 폰에서 메모리 부족으로 실패한다. 4비트(약 300MB)도 정확도는 거의 같다.
const SMALL_GPU_DTYPE = { encoder_model: 'q4', decoder_model_merged: 'q4' };

// 16비트 PCM WAV를 Float32로 읽기 (워커에는 AudioContext가 없다)
async function loadSelfTestAudio() {
  const buf = await (await fetch('selftest.wav')).arrayBuffer();
  const v = new DataView(buf);
  let p = 12;
  while (p < v.byteLength - 8) {
    const id = String.fromCharCode(v.getUint8(p), v.getUint8(p + 1), v.getUint8(p + 2), v.getUint8(p + 3));
    const size = v.getUint32(p + 4, true);
    if (id === 'data') {
      const n = size / 2, out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = v.getInt16(p + 8 + i * 2, true) / 32768;
      return out;
    }
    p += 8 + size + (size & 1);
  }
  throw new Error('selftest.wav 읽기 실패');
}

async function loadModel(modelId, device, progress_callback) {
  model = await WhisperForConditionalGeneration.from_pretrained(modelId, {
    dtype: dtypeFor(modelId, device),
    device,
    progress_callback,
  });
  const gc = model.generation_config;
  tok = {
    sot: gc.decoder_start_token_id,
    ko: gc.lang_to_id['<|ko|>'],
    en: gc.lang_to_id['<|en|>'],
    transcribe: gc.task_to_id['transcribe'],
    noTs: gc.no_timestamps_token_id,
    prev: tokenizer.model.tokens_to_ids.get('<|startofprev|>'),
  };
}

// 샘플 음성("Hello, this is a quick test.")을 전사해서 결과가 맞는지 확인. 워밍업도 겸한다.
async function selfTest() {
  try {
    const r = await transcribe(await loadSelfTestAudio(), 'auto');
    return { ok: r.lang === 'en' && /test/i.test(r.text), text: r.text };
  } catch (err) {
    return { ok: false, text: String(err?.message || err) };
  }
}

async function load(modelId, preferred) {
  const progress_callback = (p) => {
    if (p.status === 'progress') {
      self.postMessage({ type: 'progress', file: p.file, loaded: p.loaded, total: p.total });
    }
  };

  [tokenizer, processor] = await Promise.all([
    AutoTokenizer.from_pretrained(modelId, { progress_callback }),
    AutoProcessor.from_pretrained(modelId, { progress_callback }),
  ]);

  let device = preferred !== 'wasm' && (await hasWebGPU()) ? 'webgpu' : 'wasm';
  let test = { ok: false, text: '' };
  if (device === 'webgpu') {
    try {
      await loadModel(modelId, device, progress_callback);
      self.postMessage({ type: 'status', text: 'GPU 결과 확인 중…' });
      test = await selfTest();
    } catch (err) {
      test = { ok: false, text: String(err?.message || err) };
    }
    // 기기에 따라 GPU 결과가 깨지는 경우가 있어서, 틀리면 CPU로 바꾼다
    if (!test.ok) {
      try { await model?.dispose(); } catch {}
      device = 'wasm';
      self.postMessage({ type: 'status', text: 'GPU 결과가 이상해서 CPU 모드로 바꾸는 중…' });
    }
  }
  if (device === 'wasm') {
    await loadModel(modelId, device, progress_callback);
    test = await selfTest();
  }
  current = { modelId, device };
  self.postMessage({ type: 'ready', device, selftest: test });
}

// GPU가 첫 전사만 빠르고 그다음부터 매번 30초씩 걸리는 PC가 있었다 (CPU는 같은 10초 소리를 3초에 처리).
// 브라우저가 GPU 작업을 늦추는 경우라 미리 알 수 없어서, 전사할 때마다 시간을 재고
// 4초 넘게 걸리고 소리 길이의 2배를 넘기면 CPU로 바꾼다. 한 번 바꾸면 이 워커에서는 다시 GPU로 가지 않는다.
let current = null;
async function checkGpuSpeed(ms, samples) {
  if (current?.device !== 'webgpu') return;
  const audioMs = (samples / 16000) * 1000;
  if (ms < 4000 || ms < audioMs * 2) return;
  self.postMessage({ type: 'status', text: 'GPU가 느려서 CPU로 바꾸는 중…' });
  try { await model?.dispose(); } catch {}
  const progress_callback = () => {};
  await loadModel(current.modelId, 'wasm', progress_callback);
  current.device = 'wasm';
  self.postMessage({ type: 'device', device: 'wasm', reason: 'slow-gpu' });
}

// maxTokens: 실시간 짧은 구간은 200이면 충분하고, 녹음 후 정밀 전사(최대 30초)는 더 길게 쓴다.
// Whisper 디코더는 최대 448 토큰이라 앞의 특수 토큰과 힌트를 빼고 남는 만큼만 쓴다.
//
// prompt: 사용자가 고친 말 목록(예: "요기이소, 분기 예산"). Whisper의 '앞 문맥' 자리
// (<|startofprev|> 뒤)에 넣으면, 비슷한 소리를 들었을 때 그 표기를 고르는 쪽으로 기운다.
// 모델을 다시 학습시키지 않고 고친 내용을 반영하는 Whisper의 표준 방법이다.
const PROMPT_MAX = 120; // 토큰 (한글은 글자당 1~2토큰). 길면 느려지고, 힌트를 그대로 따라 쓰는 일이 늘어난다
async function transcribe(audio, langMode, maxTokens = 200, prompt = '') {
  const inputs = await processor(audio);
  const langIds = langMode === 'ko' ? [tok.ko] : langMode === 'en' ? [tok.en] : [tok.ko, tok.en];
  let prefix = [];
  if (prompt && tok.prev != null) {
    const ids = tokenizer.encode(' ' + prompt.trim(), { add_special_tokens: false }).slice(0, PROMPT_MAX);
    if (ids.length) prefix = [tok.prev, ...ids];
  }
  const logits_processor = new LogitsProcessorList();
  logits_processor.push(new LanguageForcer(langIds, tok.transcribe, tok.noTs, prefix.length));

  const out = await model.generate({
    ...inputs,
    decoder_input_ids: [...prefix, tok.sot],
    logits_processor,
    max_new_tokens: Math.min(440, maxTokens, 444 - prefix.length),
    no_repeat_ngram_size: 0,
  });
  const seq = out.tolist()[0].map(Number).slice(prefix.length);
  // GPU에서는 다 쓴 텐서를 직접 풀어 줘야 한다. 안 풀면 두 번째 전사부터 10배 넘게 느려졌다(PC에서 확인)
  for (const t of [out, ...Object.values(inputs)]) { try { t?.dispose?.(); } catch {} }
  const lang = seq[1] === tok.ko ? 'ko' : 'en';
  const text = tokenizer.decode(seq, { skip_special_tokens: true }).trim();
  // 말이 거의 없는 구간에서는 힌트 목록을 그대로 받아 적는 경우가 있어서, 그러면 힌트 없이 다시 한다
  if (prefix.length && echoesPrompt(text, prompt)) return transcribe(audio, langMode, maxTokens, '');
  return { lang, text };
}

// 결과가 힌트 낱말 2개 이상을 늘어놓은 것뿐이면 따라 쓴 것으로 본다.
// ("요기이소"처럼 힌트 낱말 하나만 말한 경우는 정상 결과로 둔다)
function echoesPrompt(text, prompt) {
  const norm = (s) => s.toLowerCase().replace(/[\s.,!?·]/g, '');
  let rest = norm(text);
  let hits = 0;
  for (const term of prompt.split(/[,.:\s]+/).map(norm).filter((x) => x.length >= 2).sort((a, b) => b.length - a.length)) {
    if (rest.includes(term)) { hits++; rest = rest.split(term).join(''); }
  }
  return hits >= 2 && rest.length <= 2;
}

// 작업은 하나씩 순서대로 처리
let chain = Promise.resolve();

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'load') {
    chain = chain.then(() =>
      load(msg.model, msg.device).catch((err) => self.postMessage({ type: 'error', message: String(err?.message || err) }))
    );
  } else if (msg.type === 'transcribe') {
    chain = chain.then(async () => {
      try {
        const t0 = performance.now();
        const r = await transcribe(msg.audio, msg.lang, msg.maxTokens, msg.prompt);
        const ms = performance.now() - t0;
        self.postMessage({ type: 'result', id: msg.id, ...r, ms });
        await checkGpuSpeed(ms, msg.audio.length);
      } catch (err) {
        self.postMessage({ type: 'result', id: msg.id, lang: null, text: '', error: String(err?.message || err) });
      }
    });
  }
};
