using System;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;
using UnityEngine.UI;

namespace AngryGroupmates
{
    /// <summary>
    /// Bottom-right camera preview: the live Gemini colour frame with the
    /// tracked skeleton drawn on it, produced by the Python bridge and shipped
    /// as JPEG datagrams on a second UDP port.
    ///
    /// Unity only displays these pixels — it never derives joints, hits or
    /// any other result from the image.  A background thread copies the newest
    /// datagram; JPEG decoding happens on the main thread.  The panel hides
    /// itself when previews stop arriving, so no stale frame is left on
    /// screen after the bridge exits.
    /// </summary>
    public sealed class CameraPreviewOverlay : MonoBehaviour
    {
        [Tooltip("UDP port the Python bridge sends preview JPEGs to.")]
        public int port = 9001;

        [Tooltip("Seconds without a preview packet before the panel hides.")]
        public float timeoutSeconds = 0.75f;

        // Wire header shared with unity_snapshot_bridge.PREVIEW_MAGIC:
        // 4 magic bytes + little-endian uint32 sequence, then JPEG bytes.
        private static readonly byte[] Magic = { (byte)'A', (byte)'G', (byte)'P', (byte)'V' };
        private const int HeaderBytes = 8;

        // UI references, filled by Initialize() from the HUD builder.
        private GameObject panelRoot;
        private RectTransform frameRect;
        private RawImage frameImage;

        // Runtime texture that receives every decoded JPEG.
        private Texture2D texture;

        // Socket-thread state: only the newest payload and its timestamp cross
        // threads, always under the gate lock.
        private readonly object gate = new object();
        private UdpClient client;
        private Thread receiveThread;
        private volatile bool running;
        private byte[] latestJpeg;
        private uint latestSequence;
        private bool hasLatestSequence;
        private string threadError;

        // Main-thread presentation state.
        private bool visible;
        private long lastDecodeTimestamp;
        private float aspect;

        internal float DecodedFrameAgeSeconds => lastDecodeTimestamp == 0 ? -1f :
            (float)((System.Diagnostics.Stopwatch.GetTimestamp() - lastDecodeTimestamp) /
                (double)System.Diagnostics.Stopwatch.Frequency);

        internal bool Listening => running;

        /// <summary>
        /// Hands the overlay the panel and RawImage the HUD built.  Runs before
        /// Start(), while every Unity object is still alive.
        /// </summary>
        public void Initialize(GameObject panel, RawImage image)
        {
            panelRoot = panel;
            frameImage = image;
            frameRect = image.rectTransform;
        }

        private void Start()
        {
            if (SkeletonReplayView.IsReplayLaunch)
            {
                enabled = false;
                return;
            }
            port = SnapshotProtocol.LocalPort(port, 1);
            if (panelRoot == null || frameImage == null)
            {
                // A manually added component without a panel has nothing to
                // draw into; disable instead of logging every frame.
                Debug.LogWarning("[AngryGroupmates] CameraPreviewOverlay was not initialized by the HUD; disabling.");
                enabled = false;
                return;
            }

            // A placeholder texture; the first JPEG replaces its pixels and
            // resizes it to the camera resolution.
            texture = new Texture2D(2, 2, TextureFormat.RGBA32, false);
            texture.wrapMode = TextureWrapMode.Clamp;
            texture.filterMode = FilterMode.Bilinear;
            frameImage.texture = texture;

            // The preview stays hidden until a live frame arrives.
            panelRoot.SetActive(false);

            try
            {
                client = new UdpClient(new IPEndPoint(IPAddress.Loopback, port));
                // JPEG datagrams are several kilobytes; a large receive buffer
                // keeps a whole picture from being dropped while the main
                // thread renders a frame.
                client.Client.ReceiveBufferSize = 256 * 1024;
            }
            catch (Exception e)
            {
                // A busy port only costs the preview, never the game.
                Debug.LogWarning($"[AngryGroupmates] Preview UDP bind on port {port} failed: {e.Message}");
                client = null;
                return;
            }

            running = true;
            receiveThread = new Thread(ReceiveLoop)
            {
                IsBackground = true,
                Name = "CameraPreviewUdpReceiver"
            };
            receiveThread.Start();
            Debug.Log($"[AngryGroupmates] Camera preview receiver listening on port {port}.");
        }

        private void OnDestroy()
        {
            running = false;
            try { client?.Close(); } catch { /* socket already closed */ }
            if (receiveThread != null && receiveThread.IsAlive) receiveThread.Join(200);
            if (texture != null) Destroy(texture);
        }

        /// <summary>
        /// Blocking receive loop.  Never touches Unity APIs; only well-formed
        /// preview datagrams (magic + header) are kept, so stray commands on
        /// this port cannot reach the JPEG decoder.
        /// </summary>
        private void ReceiveLoop()
        {
            IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
            while (running)
            {
                try
                {
                    byte[] packet = client.Receive(ref remote);
                    if (packet.Length <= HeaderBytes) continue;

                    // Validate the magic before trusting the packet.
                    bool magicOk = true;
                    for (int i = 0; i < Magic.Length; i++)
                    {
                        if (packet[i] != Magic[i]) { magicOk = false; break; }
                    }
                    if (!magicOk) continue;

                    // Sequence is little-endian uint32 after the magic.
                    uint sequence = (uint)(packet[4] | (packet[5] << 8) | (packet[6] << 16) | (packet[7] << 24));
                    byte[] jpeg = new byte[packet.Length - HeaderBytes];
                    Buffer.BlockCopy(packet, HeaderBytes, jpeg, 0, jpeg.Length);

                    lock (gate)
                    {
                        // Compare in uint32 space so the preview still accepts
                        // new frames after the sender's millisecond stamp wraps.
                        uint advance = unchecked(sequence - latestSequence);
                        if (hasLatestSequence && (advance == 0 || advance >= 0x80000000u)) continue;
                        latestJpeg = jpeg;
                        latestSequence = sequence;
                        hasLatestSequence = true;
                    }
                }
                catch (SocketException e)
                {
                    if (!running) break;
                    lock (gate) threadError = "socket error: " + e.Message;
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (Exception e)
                {
                    lock (gate) threadError = "receive error: " + e.Message;
                    break;
                }
            }
        }

        private void Update()
        {
            if (client == null || panelRoot == null) return;

            string error;
            lock (gate) { error = threadError; threadError = null; }
            if (!string.IsNullOrEmpty(error))
            {
                Debug.LogWarning($"[AngryGroupmates] Camera preview receiver stopped: {error}");
            }

            byte[] jpeg;
            lock (gate)
            {
                jpeg = latestJpeg;
                // Take ownership so each picture is decoded exactly once.
                latestJpeg = null;
            }

            if (jpeg != null)
            {
                // ImageConversion decodes JPEG on the main thread, which is
                // where Update already runs.
                if (ImageConversion.LoadImage(texture, jpeg))
                {
                    // Fit the picture to the camera's real aspect ratio
                    // (Gemini profiles are usually 4:3) instead of stretching.
                    float newAspect = texture.width / (float)texture.height;
                    if (!Mathf.Approximately(newAspect, aspect))
                    {
                        aspect = newAspect;
                        frameRect.sizeDelta = new Vector2(
                            frameRect.sizeDelta.x, frameRect.sizeDelta.x / aspect);
                    }

                    lastDecodeTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
                    SetVisible(true);
                }
            }

            // Hide once previews stop, so the corner never shows a frozen
            // frame from an earlier Play session.
            if (visible)
            {
                double age = (System.Diagnostics.Stopwatch.GetTimestamp() - lastDecodeTimestamp)
                             / (double)System.Diagnostics.Stopwatch.Frequency;
                if (age > timeoutSeconds) SetVisible(false);
            }
        }

        /// <summary>Shows or hides the whole preview panel.</summary>
        private void SetVisible(bool value)
        {
            if (visible == value) return;
            visible = value;
            panelRoot.SetActive(value);
        }
    }
}
