/**
 * Miloxi Xmax AI Real-Time Controller
 * Wraps @xmaxai/web-sdk (v2.2.x browser bundle) for:
 *  - API key validation & live credit balance lookup
 *  - Reference image upload to Xmax object storage (cached per file)
 *  - Physical-camera-first selection (skips OBS Virtual Camera)
 *  - WebRTC real-time character swap / try-on / restyle with live mid-stream updates
 *  - Zero-chrome frame relay into the shared frameless `Miloxi OBS Preview` window
 */

import {
  CameraPosition,
  RealtimeCamera,
  RealtimeCameraFormat,
  RealtimeConfiguration,
  RealtimeContext,
  RealtimeMicrophone,
  RealtimeModel,
  VideoContentMode,
  XmaxClient,
  XmaxConfiguration,
  XmaxEnvironment,
  XmaxError,
  XmaxLoggerOption,
  XmaxRealtimeVideoView,
} from "./vendor/xmax/index.js";

export const XMAX_MODELS = {
  "x2.2": {
    id: RealtimeModel.x2_2,
    label: "Xmax X2.2 · 1080p HD",
    shortLabel: "X2.2 · 1080p",
    rateText: "1 cr/s (~$6/hr)",
    formats: [
      { key: RealtimeCameraFormat.resolution1920x1080, label: "1920×1080 · 16:9 Full HD", w: 1920, h: 1080 },
      { key: RealtimeCameraFormat.resolution1536x1152, label: "1536×1152 · 4:3 Studio", w: 1536, h: 1152 },
      { key: RealtimeCameraFormat.resolution1408x1408, label: "1408×1408 · 1:1 Square", w: 1408, h: 1408 },
      { key: RealtimeCameraFormat.resolution1080x1920, label: "1080×1920 · 9:16 Vertical", w: 1080, h: 1920 },
      { key: RealtimeCameraFormat.resolution1152x1536, label: "1152×1536 · 3:4 Portrait", w: 1152, h: 1536 },
    ],
  },
  "x2.2-flash": {
    id: RealtimeModel.x2_2_flash,
    label: "Xmax X2.2 Flash · 720p Fast",
    shortLabel: "X2.2 Flash · 720p",
    rateText: "0.5 cr/s (~$3/hr)",
    formats: [
      { key: RealtimeCameraFormat.resolution1280x704, label: "1280×704 · 16:9 HD Fast", w: 1280, h: 704 },
      { key: RealtimeCameraFormat.resolution1024x768, label: "1024×768 · 4:3 Fast", w: 1024, h: 768 },
      { key: RealtimeCameraFormat.resolution960x960, label: "960×960 · 1:1 Square", w: 960, h: 960 },
      { key: RealtimeCameraFormat.resolution704x1280, label: "704×1280 · 9:16 Vertical", w: 704, h: 1280 },
      { key: RealtimeCameraFormat.resolution768x1024, label: "768×1024 · 3:4 Portrait", w: 768, h: 1024 },
    ],
  },
};

export const XMAX_PROMPT_PRESETS = [
  {
    id: "swap",
    label: "Character Swap",
    prompt: "视频中角色替换成参考图中角色",
    hint: "Replaces you with the reference character while matching expressions, gestures & body motion.",
  },
  {
    id: "tryon",
    label: "Outfit Try-On",
    prompt: "视频中人物衣服替换成参考图中衣服",
    hint: "Replaces clothing with the garment in your reference image.",
  },
  {
    id: "restyle",
    label: "Style Transfer",
    prompt: "视频风格变为参考图指定的风格",
    hint: "Transforms your live feed into the artistic style of the reference image.",
  },
  {
    id: "companion",
    label: "AI Companion",
    prompt: "指定角色在场景中互动",
    hint: "Brings the reference character into your live camera scene.",
  },
];

function resolveEnv(envName) {
  return envName === "china" ? XmaxEnvironment.china : XmaxEnvironment.global;
}

export function formatXmaxError(err) {
  const xerr = XmaxError.from(err);
  const parts = [];
  if (xerr.message) parts.push(xerr.message);
  if (xerr.code && !xerr.message.includes(xerr.code)) parts.push(`[${xerr.code}]`);
  return parts.join(" ") || "Unexpected Xmax SDK error";
}

export async function verifyXmaxApiKey(apiKey, environment = "global") {
  const cleanKey = (apiKey || "").trim();
  if (!cleanKey) {
    throw new Error("Please enter your Xmax API key.");
  }
  const client = new XmaxClient(
    new XmaxConfiguration({
      apiKey: cleanKey,
      environment: resolveEnv(environment),
      loggerOptions: XmaxLoggerOption.none,
    })
  );
  client.configuration.validate();
  const balance = await client.getCreditBalance();
  return {
    ok: true,
    balance: Number(balance?.currentBalance ?? 0),
  };
}

export class XmaxStudioEngine {
  constructor({ obsChannel, localHost, remoteHost, callbacks = {} }) {
    this.obsChannel = obsChannel;
    this.localHost = localHost;
    this.remoteHost = remoteHost;
    this.cb = callbacks;

    this.client = null;
    this.storage = null;
    this.realtime = null;
    this.localStream = null;
    this.remoteStream = null;

    this.localView = null;
    this.remoteView = null;

    // Dedicated offscreen video + canvas for crisp, reliable BroadcastChannel relay to Miloxi OBS Preview
    this.relayVideo = document.createElement("video");
    this.relayVideo.muted = true;
    this.relayVideo.autoplay = true;
    this.relayVideo.playsInline = true;
    this.relayCanvas = document.createElement("canvas");
    this.relayCtx = this.relayCanvas.getContext("2d", { alpha: false });
    this.relayActive = false;
    this.relayBusy = false;
    this.relayRaf = null;
    this.relayVfc = null;
    this.lastRelayAt = 0;

    this.apiKey = "";
    this.environment = "global";
    this.modelKey = "x2.2";
    this.mirrorOutput = false;
    this.isStreaming = false;
    this.sessionStartAt = 0;

    // Upload cache: avoid re-uploading identical reference images on restart/prompt tweaks
    this.uploadedFileSig = null;
    this.uploadedUrl = null;
  }

  configure(apiKey, environment = "global") {
    const clean = (apiKey || "").trim();
    const env = environment === "china" ? "china" : "global";
    const changed = clean !== this.apiKey || env !== this.environment;
    this.apiKey = clean;
    this.environment = env;
    if (changed) {
      this.uploadedFileSig = null;
      this.uploadedUrl = null;
    }
    if (clean) {
      this.client = new XmaxClient(
        new XmaxConfiguration({
          apiKey: clean,
          environment: resolveEnv(env),
          loggerOptions: XmaxLoggerOption.business,
        })
      );
      this.storage = this.client.createStorageService();
    } else {
      this.client = null;
      this.storage = null;
    }
  }

  async fetchBalance() {
    if (!this.client) return null;
    const res = await this.client.getCreditBalance();
    return Number(res?.currentBalance ?? 0);
  }

  setMirror(enabled) {
    this.mirrorOutput = Boolean(enabled);
    if (this.remoteView) {
      this.remoteView.isMirrored = this.mirrorOutput;
    }
  }

  async uploadReferenceIfNeeded(file) {
    if (!file) return undefined;
    if (!this.storage) throw new Error("Xmax API key is not configured.");
    const sig = `${file.name}:${file.size}:${file.lastModified}:${this.environment}`;
    if (this.uploadedFileSig === sig && this.uploadedUrl) {
      return this.uploadedUrl;
    }

    const safeName = (file.name || "reference.png").replace(/[\\/]/g, "_");
    this.cb.onUploadProgress?.(0, file.size || 1, "Uploading reference character to Xmax…");
    const stored = await this.storage.uploadImage({
      data: file,
      fileName: safeName,
      contentType: file.type || "image/png",
      onProgress: (loaded, total) => {
        this.cb.onUploadProgress?.(loaded, total || file.size || 1);
      },
    });
    this.uploadedFileSig = sig;
    this.uploadedUrl = stored.url;
    this.cb.onUploadProgress?.(1, 1, "Reference uploaded");
    return stored.url;
  }

  _bindRelayTrack(mediaTrack) {
    if (!mediaTrack) {
      this._stopRelayLoop();
      this.relayVideo.srcObject = null;
      return;
    }
    const stream = new MediaStream([mediaTrack]);
    this.relayVideo.srcObject = stream;
    this.relayVideo.play().catch(() => {});
    this._startRelayLoop();
  }

  _startRelayLoop() {
    if (this.relayActive) return;
    this.relayActive = true;
    this.relayBusy = false;

    const pushFrame = () => {
      if (!this.relayActive) return;

      // Prefer dedicated relayVideo, fall back to SDK remoteView's internal videoElement
      const srcVid =
        this.relayVideo.readyState >= 2 && this.relayVideo.videoWidth > 0
          ? this.relayVideo
          : this.remoteView?.videoElement &&
              this.remoteView.videoElement.readyState >= 2 &&
              this.remoteView.videoElement.videoWidth > 0
            ? this.remoteView.videoElement
            : null;

      const now = performance.now();
      // Cap at ~30 FPS (32ms) so BroadcastChannel stays crisp and CPU stays cool
      if (srcVid && !this.relayBusy && now - this.lastRelayAt >= 32) {
        const w = srcVid.videoWidth;
        const h = srcVid.videoHeight;
        if (w > 0 && h > 0) {
          this.lastRelayAt = now;
          this.relayBusy = true;
          if (this.relayCanvas.width !== w || this.relayCanvas.height !== h) {
            this.relayCanvas.width = w;
            this.relayCanvas.height = h;
          }
          try {
            this.relayCtx.drawImage(srcVid, 0, 0, w, h);
            this.relayCanvas.toBlob(
              (blob) => {
                if (blob && this.relayActive && this.obsChannel) {
                  this.obsChannel.postMessage({
                    type: "loxi-preview-frame",
                    blob,
                    width: w,
                    height: h,
                    mirror: this.mirrorOutput,
                  });
                }
                this.relayBusy = false;
              },
              "image/jpeg",
              0.9
            );
          } catch {
            this.relayBusy = false;
          }
        }
      }

      if (!this.relayActive) return;
      if (typeof this.relayVideo.requestVideoFrameCallback === "function" && this.relayVideo.srcObject) {
        this.relayVfc = this.relayVideo.requestVideoFrameCallback(() => pushFrame());
      } else {
        this.relayRaf = requestAnimationFrame(() => pushFrame());
      }
    };

    this.relayRaf = requestAnimationFrame(() => pushFrame());
  }

  _stopRelayLoop() {
    this.relayActive = false;
    this.relayBusy = false;
    if (this.relayRaf != null) {
      cancelAnimationFrame(this.relayRaf);
      this.relayRaf = null;
    }
    if (this.relayVfc != null && typeof this.relayVideo.cancelVideoFrameCallback === "function") {
      try {
        this.relayVideo.cancelVideoFrameCallback(this.relayVfc);
      } catch {}
      this.relayVfc = null;
    }
  }

  async start({
    modelKey = "x2.2",
    formatKey,
    cameraDeviceId,
    prompt,
    referenceFile,
    faceRestoration = false,
    mirror = false,
  }) {
    if (!this.client) {
      throw new Error("Please connect your Xmax API key first.");
    }
    if (this.isStreaming) {
      await this.stop();
    }

    const modelSpec = XMAX_MODELS[modelKey] || XMAX_MODELS["x2.2"];
    this.modelKey = modelKey;
    this.mirrorOutput = Boolean(mirror);
    const chosenFormat = formatKey || modelSpec.formats[0].key;

    try {
      this.cb.onPhase?.("Uploading reference image…");
      const referencePath = referenceFile
        ? await this.uploadReferenceIfNeeded(referenceFile)
        : undefined;

      this.cb.onPhase?.("Initializing Xmax WebRTC engine…");
      this.realtime = this.client.createRealtimeManager(
        new RealtimeConfiguration({
          model: modelSpec.id,
          isAdaptiveQualityEnabled: true,
        })
      );

      // Attach lifecycle, telemetry, and remote track observers
      await this.realtime.setStateListener((state) => {
        this.cb.onState?.(state);
        if (state.reason?.kind === "failure") {
          this.cb.onError?.(formatXmaxError(state.reason.error));
        }
      });

      await this.realtime.setDownlinkVideoStatisticsListener((stats) => {
        this.cb.onDownlinkStats?.(stats);
      });

      await this.realtime.setNetworkQualityListener((q) => {
        this.cb.onNetworkQuality?.(q);
      });

      this.realtime.setRemoteMediaTracksListener((tracks) => {
        if (tracks?.videoTrack) {
          this._bindRelayTrack(tracks.videoTrack);
        } else {
          this._bindRelayTrack(null);
        }
      });

      // SDK requires a mounted local view for camera readiness (`Preparing -> Ready`)
      this.localHost.innerHTML = "";
      this.localView = new XmaxRealtimeVideoView({
        videoContentMode: VideoContentMode.fit,
        isInteractionEnabled: false,
        fadeInDurationMs: 0,
      });
      this.localView.attach(this.localHost);

      this.remoteHost.innerHTML = "";
      this.remoteView = new XmaxRealtimeVideoView({
        videoContentMode: VideoContentMode.fit,
        isInteractionEnabled: false,
        fadeInDurationMs: 120,
      });
      this.remoteView.isMirrored = this.mirrorOutput;
      this.remoteView.attach(this.remoteHost);

      this.cb.onPhase?.("Opening webcam…");
      const camera = cameraDeviceId
        ? RealtimeCamera.device(cameraDeviceId)
        : RealtimeCamera.position(CameraPosition.front);

      this.localStream = await this.realtime.createLocalCameraStream({
        videoFormat: chosenFormat,
        camera,
        microphone: RealtimeMicrophone.disabled,
        mirror: false,
      });
      this.localView.track = this.localStream.videoTrack;

      this.cb.onPhase?.(`Connecting ${modelSpec.shortLabel} stream…`);
      const context = new RealtimeContext({
        prompt: (prompt || XMAX_PROMPT_PRESETS[0].prompt).trim(),
        ...(referencePath ? { referencePath } : {}),
      });

      this.remoteStream = await this.realtime.startGeneration({
        localStream: this.localStream,
        context,
        faceRestoration: Boolean(faceRestoration),
      });

      if (this.remoteStream?.videoTrack) {
        this.remoteView.track = this.remoteStream.videoTrack;
      }

      // Ensure relay loop starts even if remoteMediaTracksListener fired before videoElement settled
      this._startRelayLoop();

      this.isStreaming = true;
      this.sessionStartAt = Date.now();
      this.cb.onStarted?.({ model: modelSpec, format: chosenFormat });
    } catch (err) {
      await this.stop({ silent: true });
      throw new Error(formatXmaxError(err));
    }
  }

  async updateLiveContext({ prompt, referenceFile, faceRestoration = false }) {
    if (!this.isStreaming || !this.realtime || !this.localStream) {
      throw new Error("Start a live session before applying live updates.");
    }
    const referencePath = referenceFile
      ? await this.uploadReferenceIfNeeded(referenceFile)
      : this.uploadedUrl || undefined;

    const context = new RealtimeContext({
      prompt: (prompt || XMAX_PROMPT_PRESETS[0].prompt).trim(),
      ...(referencePath ? { referencePath } : {}),
    });

    await this.realtime.startGeneration({
      localStream: this.localStream,
      context,
      faceRestoration: Boolean(faceRestoration),
    });
  }

  async stop({ silent = false } = {}) {
    this._stopRelayLoop();
    this.relayVideo.srcObject = null;
    this.isStreaming = false;
    this.sessionStartAt = 0;

    if (this.remoteView) {
      try { this.remoteView.track = undefined; } catch {}
      try { this.remoteView.detach(); } catch {}
      this.remoteView = null;
    }
    if (this.localView) {
      try { this.localView.track = undefined; } catch {}
      try { this.localView.detach(); } catch {}
      this.localView = null;
    }

    const rt = this.realtime;
    this.realtime = null;
    this.localStream = null;
    this.remoteStream = null;

    if (rt) {
      try {
        await rt.close();
      } catch {}
    }

    if (this.obsChannel) {
      this.obsChannel.postMessage({ type: "loxi-preview-clear" });
    }

    if (!silent) {
      this.cb.onStopped?.();
    }
  }
}
