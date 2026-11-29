using System;
using System.Runtime.InteropServices;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Receives full JSON snapshots over UDP from the Python tracker. Parsing
    /// and bone conversion happen on the Unity main thread; a background thread
    /// only copies the newest datagram so rendering never blocks on the socket.
    ///
    /// The source returns false when no packet arrives for
    /// <see cref="timeoutSeconds"/>, which lets the HUD show a disconnect
    /// instead of pretending the last frame is still live.
    /// </summary>
    public sealed class UdpSnapshotSource : MonoBehaviour, ISnapshotSource
    {
        [Tooltip("UDP port the Python exporter sends to.")]
        public int port = 9000;

        [Tooltip("Seconds without a packet before the stream is treated as disconnected.")]
        public float timeoutSeconds = 0.5f;

        [Tooltip("Capture-camera reference used to map OpenCV camera space into the scene.")]
        public Transform poseCamera;

        [Tooltip("Hero root whose local space PoseFrame uses.")]
        public Transform heroRoot;

        private readonly SnapshotPoseAdapter adapter = new SnapshotPoseAdapter();

        // The socket thread and the main thread share only these fields.
        private readonly object gate = new object();
        private UdpClient client;
        private Thread receiveThread;
        private volatile bool running;
        private string latestJson;
        private long latestTimestamp;
        private string threadError;

        // Most recent bridge endpoint, stored under gate. The receive thread
        // overwrites it every packet; restart requests are sent back there.
        private IPEndPoint replyEndpoint;

        // Main-thread-only parse state.
        private string lastParsedJson;
        private string lastBadJson;
        private string status = "idle";
        private SnapshotTimingDto pendingTiming;
        private int lastTimedSourceFrame = int.MinValue;
        private float nextHealthAt;
        private long timingReceived;
        private long timingApplied;
        private double timingClockOffsetS = double.NaN;

#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
        [DllImport("kernel32.dll")]
        private static extern bool QueryPerformanceCounter(out long count);

        [DllImport("kernel32.dll")]
        private static extern bool QueryPerformanceFrequency(out long frequency);
#endif

        private void AlignTimingClock()
        {
#if UNITY_EDITOR_WIN || UNITY_STANDALONE_WIN
            // Unity Mono may expose a process-relative Stopwatch origin. Map it
            // to the system QPC origin used by Python's perf_counter.
            if (!QueryPerformanceFrequency(out long frequency) ||
                frequency != System.Diagnostics.Stopwatch.Frequency) return;
            long shortest = long.MaxValue;
            for (int sample = 0; sample < 3; sample++)
            {
                long before = System.Diagnostics.Stopwatch.GetTimestamp();
                if (!QueryPerformanceCounter(out long host)) return;
                long after = System.Diagnostics.Stopwatch.GetTimestamp();
                long width = after - before;
                if (width >= shortest) continue;
                shortest = width;
                timingClockOffsetS = (host - before - width * .5) / frequency;
            }
#endif
        }

        [Serializable]
        private sealed class TimingReport
        {
            public int sequence;
            public int source_frame_id;
            public double capture_host_s;
            public double sent_host_s;
            public double received_host_s;
            public double applied_host_s;
            public double glove_host_s;
            public GloveTimingState left;
            public GloveTimingState right;
        }

        [Serializable]
        private sealed class StreamHealth
        {
            public float unity_elapsed_s;
            public string view;
            public bool focused;
            public string stream_status;
            public string round_status;
            public int applied_sequence;
            public int source_frame_id;
            public double udp_age_s;
            public float preview_age_s;
        }

        internal bool HasStreamTiming => lastTimedSourceFrame != int.MinValue;

        internal void LogStreamHealth(string view, float previewAgeS, float now)
        {
            if (!HasStreamTiming || now < nextHealthAt) return;
            nextHealthAt = now + 1f;
            long receivedAt;
            lock (gate) receivedAt = latestTimestamp;
            var report = new StreamHealth
            {
                unity_elapsed_s = now,
                view = view,
                focused = Application.isFocused,
                stream_status = status,
                round_status = adapter.Intercept?.status ?? "",
                applied_sequence = adapter.SampleSequence,
                source_frame_id = lastTimedSourceFrame,
                udp_age_s = receivedAt == 0 ? -1 :
                    (System.Diagnostics.Stopwatch.GetTimestamp() - receivedAt) /
                    (double)System.Diagnostics.Stopwatch.Frequency,
                preview_age_s = previewAgeS,
            };
            Debug.Log("DEPTHSTRIKE_STREAM " + JsonUtility.ToJson(report));
        }

        internal bool HasGloveTiming => pendingTiming != null && status == "live"
            && !double.IsNaN(timingClockOffsetS);

        internal void LogGloveTiming(GloveTimingState left, GloveTimingState right)
        {
            if (!HasGloveTiming) return;
            SnapshotTimingDto timing = pendingTiming;
            pendingTiming = null;
            double frequency = System.Diagnostics.Stopwatch.Frequency;
            var report = new TimingReport
            {
                sequence = adapter.SampleSequence,
                source_frame_id = timing.source_frame_id,
                capture_host_s = timing.capture_host_s,
                sent_host_s = timing.sent_host_s,
                received_host_s = timingClockOffsetS + timingReceived / frequency,
                applied_host_s = timingClockOffsetS + timingApplied / frequency,
                glove_host_s = timingClockOffsetS + System.Diagnostics.Stopwatch.GetTimestamp() / frequency,
                left = left,
                right = right,
            };
            Debug.Log("DEPTHSTRIKE_TIMING " + JsonUtility.ToJson(report));
        }

        /// <summary>Human-readable stream state for the HUD / debug display.</summary>
        public string Status => status;

        internal bool Listening => running;
        internal int Port => port;

        /// <summary>Adapter holding pose, game counters, projectiles and events.</summary>
        public SnapshotPoseAdapter Adapter => adapter;

        private void Awake()
        {
            if (poseCamera == null)
            {
                GameObject poseCameraObject = GameObject.Find("Pose Camera");
                if (poseCameraObject != null) poseCamera = poseCameraObject.transform;
            }

            if (heroRoot == null) heroRoot = transform;

            if (poseCamera == null)
            {
                Debug.LogError("[AngryGroupmates] UdpSnapshotSource has no Pose Camera reference; camera-space joints cannot be mapped.");
            }
        }

        private void Start()
        {
            if (SkeletonReplayView.IsReplayLaunch)
            {
                enabled = false;
                return;
            }
            port = SnapshotProtocol.LocalPort(port, 0);
            try
            {
                client = new UdpClient(new IPEndPoint(IPAddress.Loopback, port));
            }
            catch (Exception e)
            {
                status = "bind failed";
                Debug.LogError($"[AngryGroupmates] UDP bind on port {port} failed: {e.Message}");
                return;
            }

            running = true;
            receiveThread = new Thread(ReceiveLoop)
            {
                IsBackground = true,
                Name = "SnapshotUdpReceiver"
            };
            receiveThread.Start();
            status = "listening";
            Debug.Log($"[AngryGroupmates] UDP snapshot receiver listening on port {port}.");
        }

        private void OnDestroy()
        {
            running = false;
            try { client?.Close(); } catch { /* socket already closed */ }
            if (receiveThread != null && receiveThread.IsAlive) receiveThread.Join(200);
        }

        /// <summary>
        /// Blocking receive loop. Never touches Unity APIs; errors are handed to
        /// the main thread through threadError.
        /// </summary>
        private void ReceiveLoop()
        {
            IPEndPoint remote = new IPEndPoint(IPAddress.Any, 0);
            while (running)
            {
                try
                {
                    byte[] data = client.Receive(ref remote);
                    string json = Encoding.UTF8.GetString(data);
                    lock (gate)
                    {
                        latestJson = json;
                        latestTimestamp = System.Diagnostics.Stopwatch.GetTimestamp();
                        // Clone: Receive reuses the endpoint object next call.
                        replyEndpoint = new IPEndPoint(remote.Address, remote.Port);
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

        /// <summary>
        /// Returns the newest valid pose, or false when the stream is silent or
        /// the snapshot is incompatible.
        /// </summary>
        public bool TryGetPose(out PoseFrame frame)
        {
            frame = null;

            string error;
            lock (gate)
            {
                error = threadError;
                threadError = null;
            }
            if (!string.IsNullOrEmpty(error))
            {
                status = error;
                Debug.LogError($"[AngryGroupmates] UDP receiver stopped: {error}");
                return false;
            }

            if (client == null)
            {
                status = "not listening";
                return false;
            }

            string json;
            long timestamp;
            lock (gate)
            {
                json = latestJson;
                timestamp = latestTimestamp;
            }

            if (json == null)
            {
                status = "waiting for packets";
                return false;
            }

            double age = (System.Diagnostics.Stopwatch.GetTimestamp() - timestamp)
                         / (double)System.Diagnostics.Stopwatch.Frequency;
            if (age > timeoutSeconds)
            {
                status = "disconnected";
                return false;
            }

            // Only parse when the packet text changes; 30-60 identical frames
            // per second would otherwise allocate a DTO every LateUpdate.
            if (json != lastParsedJson)
            {
                PoseSnapshotDto snapshot;
                try
                {
                    snapshot = JsonUtility.FromJson<PoseSnapshotDto>(json);
                }
                catch (Exception e)
                {
                    status = "parse error";
                    if (json != lastBadJson)
                    {
                        Debug.LogError($"[AngryGroupmates] Snapshot JSON parse failed: {e.Message}");
                        lastBadJson = json;
                    }
                    return false;
                }

                if (snapshot == null)
                {
                    status = "parse error";
                    return false;
                }

                if (!adapter.Apply(snapshot, poseCamera, heroRoot))
                {
                    status = "invalid: " + adapter.LastError;
                    if (json != lastBadJson)
                    {
                        Debug.LogError($"[AngryGroupmates] Snapshot rejected: {adapter.LastError}");
                        lastBadJson = json;
                    }
                    return false;
                }

                lastParsedJson = json;
                status = "live";
                // JsonUtility may materialize an empty object for an omitted field.
                pendingTiming = snapshot.timing != null && snapshot.timing.sent_host_s > 0
                    && !double.IsInfinity(snapshot.timing.sent_host_s) ? snapshot.timing : null;
                lastTimedSourceFrame = pendingTiming?.source_frame_id ?? int.MinValue;
                if (pendingTiming != null)
                {
                    timingReceived = timestamp;
                    timingApplied = System.Diagnostics.Stopwatch.GetTimestamp();
                    if (double.IsNaN(timingClockOffsetS)) AlignTimingClock();
                }
            }

            frame = adapter.Frame;
            return adapter.HasFrame;
        }

        /// <summary>Events discovered since the previous call (deduplicated).</summary>
        public List<SnapshotEvent> DrainEvents()
        {
            return adapter.DrainEvents();
        }

        /// <summary>Send an input action to the local DepthStrike bridge.</summary>
        public void RequestControl(string action)
        {
            IPEndPoint target;
            lock (gate) target = replyEndpoint;
            UdpClient connection = client;
            if (connection == null || target == null || !IPAddress.IsLoopback(target.Address)) return;

            byte[] payload = Encoding.UTF8.GetBytes("control:" + action);
            try
            {
                // Send from the receiver port so Python can identify this player.
                connection.Send(payload, payload.Length, target);
            }
            catch (SocketException error)
            {
                Debug.LogWarning($"[AngryGroupmates] Control request failed: {error.Message}");
            }
            catch (ObjectDisposedException)
            {
                // The scene closed before the input could be sent.
            }
        }

        /// <summary>Asks the bridge to start another round after the result.</summary>
        public void RequestRestart()
        {
            IPEndPoint target;
            lock (gate) target = replyEndpoint;

            // No endpoint yet means no snapshot has ever arrived, so there is
            // no bridge to ask. A closed socket is equally silent.
            if (client == null || target == null) return;

            byte[] payload = Encoding.UTF8.GetBytes("reset");
            try
            {
                // A throwaway socket avoids sharing the receive socket with
                // the blocking receive thread; restarting is a rare action,
                // so the tiny allocation is irrelevant.
                using (UdpClient command = new UdpClient())
                {
                    command.Send(payload, payload.Length, target);
                }
            }
            catch (Exception e)
            {
                // A single lost restart packet only means the player can press
                // another key; it must not break the renderer or the stream.
                Debug.LogWarning($"[AngryGroupmates] Restart request failed: {e.Message}");
            }
        }
    }
}
