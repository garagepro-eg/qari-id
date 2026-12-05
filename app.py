import os, json, subprocess, numpy as np, onnxruntime as o, kaldi_native_fbank as knf
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
S = o.InferenceSession('/app/spk.onnx', providers=['CPUExecutionProvider'])
def emb(y):
    op = knf.FbankOptions(); op.frame_opts.dither = 0; op.frame_opts.samp_freq = 16000; op.mel_opts.num_bins = 80
    f = knf.OnlineFbank(op); f.accept_waveform(16000, (y * 32768).tolist()); f.input_finished()
    x = np.stack([f.get_frame(i) for i in range(f.num_frames_ready)]); x = x - x.mean(0)
    e = S.run(None, {'feats': x[None].astype(np.float32)})[0][0]
    return e / np.linalg.norm(e)
def decode(b):
    p = subprocess.run(['ffmpeg','-v','error','-i','pipe:0','-t','90','-ar','16000','-ac','1','-f','f32le','pipe:1'], input=b, capture_output=True, timeout=60)
    return np.frombuffer(p.stdout, dtype=np.float32)
class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        d = json.dumps(obj).encode(); self.send_response(code)
        self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self._send(200, {'ok': True})
    def do_POST(self):
        try:
            n = int(self.headers.get('Content-Length', 0)); b = self.rfile.read(n)
            y = decode(b)
            if len(y) < 16000 * 3: return self._send(400, {'error': 'too short'})
            seg = 16000 * 25
            if len(y) > seg:
                st = (len(y) - seg) // 2; y = y[st:st + seg]
            self._send(200, {'embedding': [round(float(v), 5) for v in emb(y)]})
        except Exception as e:
            self._send(500, {'error': str(e)[:200]})
    def log_message(self, *a): pass
ThreadingHTTPServer(('0.0.0.0', int(os.environ.get('PORT', '10000'))), H).serve_forever()
