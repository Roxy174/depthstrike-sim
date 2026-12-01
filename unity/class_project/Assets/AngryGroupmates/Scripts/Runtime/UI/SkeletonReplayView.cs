using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.UI;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

namespace AngryGroupmates
{
    /// <summary>Offline viewer for the meter-space export of an intercept round.</summary>
    public sealed class SkeletonReplayView : MonoBehaviour
    {
        private const string ReplayOption = "--depthstrike-replay";
        private const string WaitOption = "--depthstrike-replay-wait";
        private const string ProbeOption = "--depthstrike-replay-probe";
        private const string ProbeImageOption = "--depthstrike-replay-probe-image";
        private const string ProbePlaybackOption = "--depthstrike-replay-probe-playback";
        private const string ProbeCurveOption = "--depthstrike-replay-probe-curve";
        private const float ShoulderRadiusM = .10f;
        private const float ShoulderSpeedMPerSecond = .60f;
        private const float ElbowTurnDegPerSecond = 240f;
        private const float MinimumElbowSpanM = .085f;
        private const float MinimumBendDirectionM = .025f;
        private const float SidebarWidth = 352f;
        private const float HeaderHeight = 72f;
        private const float FooterHeight = 126f;
        private const float LegendHeight = 38f;
        private const float ViewInset = 18f;
        private const float EventRowHeight = 42f;
        private const float EventListHeight = 4f * EventRowHeight;
        private const float TrailSeconds = .30f;
        private const float GridSpacing = .10f;
        private const int TrailCapacity = 48;

        private static readonly Color Page = PresentationPalette.Ink;
        private static readonly Color Panel = PresentationPalette.Panel;
        private static readonly Color Control = PresentationPalette.Raised;
        private static readonly Color Rule = PresentationPalette.Rule;
        private static readonly Color TextMain = PresentationPalette.Paper;
        private static readonly Color TextMuted = PresentationPalette.Muted;
        private static readonly Color Accent = PresentationPalette.Brass;
        private static readonly Color Selection = PresentationPalette.Wine;
        private static readonly Color LeftColor = Hex(0x70C1FF);
        private static readonly Color RightColor = Hex(0xFFC178);
        private static readonly Color MissColor = PresentationPalette.Danger;
        private static readonly Color ContactColor = Hex(0xFFE3A1);
        private static readonly Color[] HandColors = { LeftColor, RightColor };
        private static readonly float[] Speeds = { 1f, .5f, .25f };
        private static readonly string[] SpeedLabels = { "1×", "0.5×", "0.25×" };

        [Serializable]
        private sealed class ReplayData
        {
            public int version;
            public double duration;
            public double max_gap_s;
            public Frame[] frames;
            public ReplayEvent[] events;
        }

        [Serializable]
        private sealed class Frame
        {
            public double t;
            public int round;
            public long id;
            public bool break_before;
            public string status;
            public Arms arms;
            public Arms observed;
            public Bird bird;
        }

        [Serializable] private sealed class Arms { public Arm left, right; }
        [Serializable] private sealed class Arm { public Joint shoulder, elbow, wrist, fist; }
        [Serializable] private sealed class Joint { public float[] p; public string state; }
        [Serializable] private sealed class Bird { public float[] p; public int id; public float radius; public string kind; }

        [Serializable]
        private sealed class ReplayEvent
        {
            public double t;
            public int round;
            public int target_id;
            public string kind;
            public string hand;
            public float[] position;
            public float[] fist;
            public Form form;
            public float radius;
        }

        [Serializable]
        private sealed class Form
        {
            public bool eligible;
            public string reason;
            public string status;
            public int quality_score = -1;
            public int bonus;
            public float[] elbow_angle_deg;
            public float[] elbow_height_ratio;
            public float[] path_deviation_ratio;
            public float coverage;
            public Curve curve;
            public FormScores subscores;
        }

        [Serializable]
        private sealed class FormScores
        {
            public float elbow_angle = -1f, elbow_height = -1f, fist_trajectory = -1f;
        }

        [Serializable]
        private sealed class Curve
        {
            public CurvePoint[] angles, heights, deviations;
            public float onset_before_s, joint_coverage;
        }

        [Serializable]
        internal sealed class CurvePoint
        {
            public float before_s, value;
            public bool connected;
        }

        private enum Provenance { Missing, Measured, Held, Predicted }

        private readonly struct Point
        {
            public readonly Vector3 Position;
            public readonly Provenance State;
            public bool Valid => State != Provenance.Missing;

            public Point(Vector3 position, Provenance state)
            {
                Position = position;
                State = state;
            }
        }

        private struct Pose
        {
            public Point Shoulder, Elbow, Wrist, Fist;
            public bool Any => Shoulder.Valid || Elbow.Valid || Wrist.Valid || Fist.Valid;
        }

        private struct ElbowBend
        {
            public bool Valid;
            public Vector3 Axis, Pole;
            public float Along, Radius;
        }

        private sealed class Bone
        {
            public Transform Solid;
            public readonly Transform[] Dashes = new Transform[4];
        }

        private sealed class ArmView
        {
            public readonly Transform[] Joints = new Transform[4];
            public readonly Transform[] Rings = new Transform[4];
            public readonly Bone[] Bones = new Bone[3];
            public LineRenderer Trail;
            public Text Tag;
            public Material Material, MutedMaterial;
        }

        private readonly ArmView[] gameArms = new ArmView[2];
        private readonly ArmView[] rawArms = new ArmView[2];
        private readonly Pose[] sampled = new Pose[2];
        private readonly Vector3[] trailPoints = new Vector3[TrailCapacity];
        private readonly Dictionary<(int, int), Bird> targets = new Dictionary<(int, int), Bird>();
        private readonly Dictionary<(int, int), ReplayEvent> hits = new Dictionary<(int, int), ReplayEvent>();
        private readonly Dictionary<string, Transform> birdViews = new Dictionary<string, Transform>();
        private readonly Dictionary<string, float> birdModelRadii = new Dictionary<string, float>();
        private readonly List<Material> materials = new List<Material>();
        private ReplayData data;
        private Point[,] shoulderTrack;
        private Point[,] elbowTrack;
        private string replayPath, loadError;
        private double clock, wholeStart, duration, maxGap;
        private int selectedEvent = -1, exactFrame = -1, shownIndex = -1, speedIndex;
        private int displayedEvent = -1;
        private bool playing, loop = true, showRaw, showTrail = true, includeCalibration, gap, orbiting;
        private float yaw = -28f, pitch = 30f, zoom = 1f, distance;
        private Vector3 pivot;
        private Camera viewCamera;
        private Shader litShader;
        private Bone shoulderBand, rawShoulderBand;
        private Transform birdFallback, activeBird, targetRing, contactCenter, contactFist, contactLink;
        private Text scaleTag, rawLegend, frameText, eventTitle, eventTime, eventNote, scoreTitle, formText, footText;
        private RectTransform canvasRect, timelineSelection;
        private Canvas canvas;
        private Font font;
        private Slider timeline;
        private ScrollRect eventScroll;
        private Button playButton, loopButton, rawButton, trailButton, calibrationButton, wholeButton;
        private Button[] eventButtons, timelineButtons, speedButtons, presetButtons;
        private Image[] eventHighlights;
        private Button jumpButton, curveButton;
        private Button[] curveMetrics;
        private RectTransform curvePanel, curveArea, curveCursor;
        private Image curveOnset;
        private StrikeCurveGraphic curveGraph;
        private Text curveMeasure, curveMin, curveMax, curveStart, curveState;
        private int curveMetric;
        private float curveBefore = .60f;
        private int highlightedEvent = -1;
        private float nextCaptionAt;
        private float nextClosePollAt;
        private bool captionDirty = true;
        private int cameraWidth, cameraHeight, presetIndex;
        private Vector3 scaleLabelPoint;
        private Vector3 lastPointer;
        private static int lastReturnFrame = -1;
        private bool embedded;
        private Scene returnScene, replayScene;
        private readonly List<GameObject> hiddenRoots = new List<GameObject>();

        public static bool IsReplayLaunch => Array.IndexOf(Environment.GetCommandLineArgs(), ReplayOption) >= 0;
        public static bool ReturnedThisFrame => lastReturnFrame == Time.frameCount;

        public static bool TryOpenEmbedded(string requestPath, bool settled)
        {
            string command = Path.ChangeExtension(requestPath, ".open");
            if (!File.Exists(command)) return false;
            string index;
            try
            {
                index = Path.GetFullPath(File.ReadAllText(command).Trim());
                File.Delete(command);
                string run = Path.GetDirectoryName(index);
                string launcherRuns = Path.GetDirectoryName(Path.GetDirectoryName(Path.GetFullPath(requestPath)));
                if (Path.GetFileName(index) != "replay.json" || run == null ||
                    !Path.GetFileName(run).StartsWith("review-3d-", StringComparison.Ordinal) ||
                    !string.Equals(Path.GetDirectoryName(run), launcherRuns, StringComparison.OrdinalIgnoreCase))
                    return false;
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException || ex is ArgumentException)
            {
                Debug.LogWarning($"[SkeletonReplay] Could not read the open request: {ex.Message}");
                return false;
            }
            if (!settled)
            {
                MarkEmbedded(index, ".closed");
                return false;
            }

            Scene game = SceneManager.GetActiveScene();
            var root = new GameObject("Settlement Skeleton Replay");
            var replay = root.AddComponent<SkeletonReplayView>();
            replay.replayPath = index;
            replay.embedded = true;
            try { replay.BeginReplay(game, waitForIndex: true); }
            catch (Exception ex)
            {
                Debug.LogError($"[SkeletonReplay] Could not open the settlement replay: {ex.Message}");
                replay.CloseReplay();
            }
            return true;
        }

        private static string ValueAfter(string[] args, string option)
        {
            int index = Array.IndexOf(args, option);
            return index >= 0 && index + 1 < args.Length && !args[index + 1].StartsWith("--")
                ? args[index + 1] : null;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSceneLoad)]
        private static void Bootstrap()
        {
            if (!IsReplayLaunch) return;
            string[] args = Environment.GetCommandLineArgs();
            var root = new GameObject("Offline Skeleton Replay");
            DontDestroyOnLoad(root);
            var replay = root.AddComponent<SkeletonReplayView>();
            replay.replayPath = ValueAfter(args, ReplayOption);
            replay.enabled = false;
            SceneManager.sceneLoaded += replay.EnterReplay;
        }

        private void EnterReplay(Scene gameScene, LoadSceneMode mode)
        {
            SceneManager.sceneLoaded -= EnterReplay;
            BeginReplay(gameScene, Array.IndexOf(Environment.GetCommandLineArgs(), WaitOption) >= 0);
        }

        private void BeginReplay(Scene gameScene, bool waitForIndex)
        {
            var timer = System.Diagnostics.Stopwatch.StartNew();
            returnScene = gameScene;
            GameObject[] gameRoots = gameScene.GetRootGameObjects();
            var configuredBirds = new List<KindPrefab>();
            foreach (GameObject root in gameRoots)
            {
                if (root == gameObject) continue;
                foreach (ProjectileViewSystem system in root.GetComponentsInChildren<ProjectileViewSystem>(true))
                    if (system.prefabs != null) configuredBirds.AddRange(system.prefabs);
                if (root.activeSelf)
                {
                    hiddenRoots.Add(root);
                    root.SetActive(false);
                }
            }

            replayScene = SceneManager.CreateScene(embedded ? $"Skeleton Replay {GetInstanceID()}" : "Skeleton Replay");
            SceneManager.SetActiveScene(replayScene);
            SceneManager.MoveGameObjectToScene(gameObject, replayScene);
            if (!embedded)
            {
                SceneManager.UnloadSceneAsync(gameScene);
                Application.runInBackground = true;
            }
            BuildCamera();
            var inputs = new GameObject("Replay Inputs", typeof(EventSystem), typeof(InputSystemUIInputModule));
            inputs.transform.SetParent(transform, false);
            // Arrow keys are reserved for stepping through source frames.
            inputs.GetComponent<EventSystem>().sendNavigationEvents = false;
            enabled = true;
            if (waitForIndex && !string.IsNullOrWhiteSpace(replayPath) && !File.Exists(replayPath))
            {
                Debug.Log("[SkeletonReplay] Waiting for the replay index.");
                BuildUi(waiting: true);
                StartCoroutine(WaitForIndex(configuredBirds, timer));
            }
            else
            {
                FinishReplay(configuredBirds, timer);
            }
        }

        private static void MarkEmbedded(string index, string extension)
        {
            try { File.WriteAllText(Path.ChangeExtension(index, extension), string.Empty); }
            catch (IOException ex) { Debug.LogWarning($"[SkeletonReplay] Could not mark {extension}: {ex.Message}"); }
            catch (UnauthorizedAccessException ex) { Debug.LogWarning($"[SkeletonReplay] Could not mark {extension}: {ex.Message}"); }
        }

        private void CloseReplay()
        {
            if (!embedded)
            {
                Application.Quit();
                return;
            }
            lastReturnFrame = Time.frameCount;
            gameObject.SetActive(false);
            if (returnScene.IsValid() && returnScene.isLoaded) SceneManager.SetActiveScene(returnScene);
            foreach (GameObject root in hiddenRoots)
                if (root != null) root.SetActive(true);
            if (replayScene.IsValid() && replayScene.isLoaded) SceneManager.UnloadSceneAsync(replayScene);
            else Destroy(gameObject);
            MarkEmbedded(replayPath, ".closed");
        }

        private IEnumerator WaitForIndex(List<KindPrefab> configuredBirds, System.Diagnostics.Stopwatch timer)
        {
            string failure = Path.ChangeExtension(replayPath, ".error.txt");
            var interval = new WaitForSecondsRealtime(.04f);
            while (!File.Exists(replayPath) && !File.Exists(failure))
                yield return interval;
            if (!File.Exists(replayPath))
            {
                try { loadError = File.ReadAllText(failure); }
                catch (IOException) { loadError = "无法读取回放索引。"; }
                catch (UnauthorizedAccessException) { loadError = "无权读取回放索引。"; }
                if (string.IsNullOrWhiteSpace(loadError)) loadError = "未生成回放索引。";
                Debug.LogError($"[SkeletonReplay] Failed to load replay: {loadError}");
            }
            canvas.gameObject.SetActive(false);
            Destroy(canvas.gameObject);
            cameraWidth = 0;
            FinishReplay(configuredBirds, timer);
        }

        private void FinishReplay(List<KindPrefab> configuredBirds, System.Diagnostics.Stopwatch timer)
        {
            if (loadError == null) LoadData();
            if (data != null) BuildWorld(configuredBirds);
            BuildUi();
            if (data != null)
            {
                SelectInitialPlayback();
                DrawSample();
                Debug.Log($"[SkeletonReplay] Loaded {data.frames.Length} frames, {data.events.Length} events in {timer.ElapsedMilliseconds} ms.");
                if (embedded) MarkEmbedded(replayPath, ".loaded");
            }

            if (Array.IndexOf(Environment.GetCommandLineArgs(), ProbeOption) >= 0)
                StartCoroutine(Probe());
        }

        private void LoadData()
        {
            try
            {
                if (string.IsNullOrWhiteSpace(replayPath))
                    throw new InvalidDataException("缺少回放文件路径");
                ReplayData parsed = JsonUtility.FromJson<ReplayData>(File.ReadAllText(replayPath));
                if (parsed == null || parsed.version != 1 || parsed.frames == null || parsed.frames.Length == 0)
                    throw new InvalidDataException("回放版本无效或没有源帧");
                for (int i = 0; i < parsed.frames.Length; ++i)
                {
                    Frame frame = parsed.frames[i];
                    if (frame == null || !Finite(frame.t) || (i > 0 && frame.t < parsed.frames[i - 1].t))
                        throw new InvalidDataException("回放帧时间无效");
                    if (VisibleBird(frame.bird))
                        targets[(frame.round, frame.bird.id)] = frame.bird;
                }
                var events = new List<ReplayEvent>();
                foreach (ReplayEvent entry in parsed.events ?? Array.Empty<ReplayEvent>())
                {
                    if (entry != null && Finite(entry.t) && !string.IsNullOrEmpty(entry.kind))
                    {
                        events.Add(entry);
                        if (IsHit(entry)) hits[(entry.round, entry.target_id)] = entry;
                    }
                }
                events.Sort((a, b) => a.t.CompareTo(b.t));
                parsed.events = events.ToArray();
                duration = parsed.frames[parsed.frames.Length - 1].t;
                if (Finite(parsed.duration)) duration = Math.Max(duration, parsed.duration);
                if (events.Count > 0) duration = Math.Max(duration, events[events.Count - 1].t);
                maxGap = Finite(parsed.max_gap_s) && parsed.max_gap_s > 0 ? parsed.max_gap_s : .12;
                wholeStart = FindRoundStart(parsed.frames);
                shoulderTrack = BuildShoulderTrack(parsed.frames, maxGap);
                elbowTrack = BuildElbowTrack(parsed.frames, shoulderTrack, maxGap);
                data = parsed;
            }
            catch (Exception ex) when (ex is IOException || ex is InvalidDataException || ex is UnauthorizedAccessException ||
                ex is ArgumentException || ex is InvalidOperationException)
            {
                loadError = ex.Message;
                Debug.LogError($"[SkeletonReplay] Failed to load replay: {ex.Message}");
            }
        }

        private static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        private static bool HasPosition(float[] p) => p != null && p.Length == 3 && Finite(p[0]) && Finite(p[1]) && Finite(p[2]);
        private static bool VisibleBird(Bird bird) => bird != null && bird.radius > 0f && Finite(bird.radius) && HasPosition(bird.p);
        private static Vector3 ToWorld(float[] p) => new Vector3(p[0], -p[1], p[2]);

        private static Point ReadPoint(Joint joint)
        {
            if (joint == null || !HasPosition(joint.p)) return default;
            Provenance state = joint.state switch
            {
                "missing" or "invalid" or "unavailable" or "lost" => Provenance.Missing,
                "held" or "hold" or "holding" or "stale" or "last_good" or "held_reference" => Provenance.Held,
                "measured" or "observed" or "raw" or "tracked" or "filtered" or
                    "interaction_center" or "judged" or "hand_surface" or "wrist_proxy" or null or "" => Provenance.Measured,
                _ => Provenance.Predicted,
            };
            return new Point(ToWorld(joint.p), state);
        }

        private static Arm GetArm(Arms arms, int side) => side == 0 ? arms?.left : arms?.right;

        private static Point At(Joint left, Joint right, float amount)
        {
            Point a = ReadPoint(left);
            Point b = ReadPoint(right);
            if (!a.Valid || !b.Valid || a.State != b.State || a.State == Provenance.Held) return a;
            return new Point(Vector3.LerpUnclamped(a.Position, b.Position, amount), a.State);
        }

        private static Pose SampleArm(Arm a, Arm b, float amount) => new Pose
        {
            Shoulder = At(a?.shoulder, b?.shoulder, amount),
            Elbow = At(a?.elbow, b?.elbow, amount),
            Wrist = At(a?.wrist, b?.wrist, amount),
            Fist = At(a?.fist, b?.fist, amount),
        };

        private static Vector3? ShoulderAnchor(Frame[] frames, int start, int end, int side)
        {
            var xs = new List<float>(24);
            var ys = new List<float>(24);
            var zs = new List<float>(24);
            for (int i = start; i < end && xs.Count < 24; ++i)
            {
                Point point = ReadPoint(GetArm(frames[i].arms, side)?.shoulder);
                if (point.State != Provenance.Measured) continue;
                xs.Add(point.Position.x);
                ys.Add(point.Position.y);
                zs.Add(point.Position.z);
            }
            float Median(List<float> values)
            {
                values.Sort();
                return (values[(values.Count - 1) / 2] + values[values.Count / 2]) * .5f;
            }
            return xs.Count == 0 ? null : new Vector3(Median(xs), Median(ys), Median(zs));
        }

        private static Point[,] BuildShoulderTrack(Frame[] frames, double gapLimit)
        {
            var track = new Point[frames.Length, 2];
            for (int start = 0; start < frames.Length;)
            {
                int end = start + 1;
                while (end < frames.Length && frames[end].round == frames[start].round) ++end;
                int opening = start;
                while (opening < end && !string.Equals(frames[opening].status, "RUNNING",
                           StringComparison.OrdinalIgnoreCase)) ++opening;
                if (opening == end) opening = start;
                for (int side = 0; side < 2; ++side)
                {
                    Vector3? reference = ShoulderAnchor(frames, opening, end, side)
                        ?? ShoulderAnchor(frames, start, opening, side);
                    if (!reference.HasValue) continue;
                    Vector3 anchor = reference.Value;
                    Point previous = default;
                    for (int i = start; i < end; ++i)
                    {
                        Point point = ReadPoint(GetArm(frames[i].arms, side)?.shoulder);
                        if (point.State == Provenance.Measured)
                        {
                            Vector3 target = anchor + Vector3.ClampMagnitude(point.Position - anchor, ShoulderRadiusM);
                            if (previous.Valid)
                            {
                                double delta = frames[i].t - frames[i - 1].t;
                                float dt = frames[i].break_before || delta > gapLimit ? 0f : (float)delta;
                                target = Vector3.Lerp(previous.Position, target, 1f - Mathf.Exp(-dt / .10f));
                                target = Vector3.MoveTowards(previous.Position, target, dt * ShoulderSpeedMPerSecond);
                            }
                            previous = new Point(target, Provenance.Measured);
                        }
                        else if (previous.Valid)
                        {
                            previous = new Point(previous.Position, Provenance.Held);
                        }
                        track[i, side] = previous;
                    }
                }
                start = end;
            }
            return track;
        }

        private static Vector3 ElbowPole(Vector3 axis, Vector3 direction)
        {
            Vector3 projected = Vector3.ProjectOnPlane(direction, axis);
            if (projected.sqrMagnitude > 1e-6f) return projected.normalized;
            projected = Vector3.ProjectOnPlane(Vector3.down, axis);
            return projected.sqrMagnitude > 1e-6f
                ? projected.normalized : Vector3.ProjectOnPlane(Vector3.forward, axis).normalized;
        }

        private static Vector3 TransportElbowPole(Vector3 axis, Vector3 previousAxis, Vector3 previousPole)
        {
            Vector3 direction = Vector3.Dot(previousAxis, axis) > -.95f
                ? Quaternion.FromToRotation(previousAxis, axis) * previousPole : previousPole;
            return ElbowPole(axis, direction);
        }

        private static Point StabilizeElbow(Point shoulder, Point wrist, Point elbow, float dt, ref ElbowBend bend)
        {
            if (!shoulder.Valid || !wrist.Valid || (!bend.Valid && !elbow.Valid)) return default;
            Vector3 span = wrist.Position - shoulder.Position;
            float length = span.magnitude;
            bool axisReliable = length >= MinimumElbowSpanM;
            Vector3 axis = axisReliable ? span / length : bend.Valid ? bend.Axis : Vector3.forward;
            Vector3 center = (wrist.Position + shoulder.Position) * .5f;
            Vector3 offset = elbow.Position - center;
            float measuredAlong = Vector3.Dot(offset, axis);
            Vector3 radial = offset - measuredAlong * axis;
            bool update = elbow.Valid && elbow.State != Provenance.Held;
            bool measured = update && elbow.State == Provenance.Measured;
            // Limits apply relative to the moving shoulder and wrist, so a punch
            // can extend quickly even while the bend direction stays continuous.
            float alongLimit = .25f * length;
            float targetAlong = Mathf.Clamp(measuredAlong, -alongLimit, alongLimit);
            float targetRadius = Mathf.Min(radial.magnitude, .22f);
            bool directionReliable = update && axisReliable && targetRadius >= MinimumBendDirectionM;
            Vector3 pole = bend.Valid
                ? TransportElbowPole(axis, bend.Axis, bend.Pole)
                : ElbowPole(axis, directionReliable ? radial : Vector3.down);
            float along = bend.Valid ? bend.Along : targetAlong;
            float radius = bend.Valid ? bend.Radius : targetRadius;
            if (bend.Valid && update)
            {
                float speed = measured ? 1.8f : .75f;
                along = Mathf.MoveTowards(along, targetAlong, dt * speed);
                radius = Mathf.MoveTowards(radius, targetRadius, dt * speed);
                if (directionReliable)
                {
                    float turn = Vector3.SignedAngle(pole, radial, axis);
                    // An inferred point on the opposite side cannot replace a
                    // previously established bend plane during an occlusion.
                    if (measured || Mathf.Abs(turn) <= 90f)
                    {
                        float limit = (measured ? ElbowTurnDegPerSecond : 100f) * dt;
                        pole = Quaternion.AngleAxis(Mathf.Clamp(turn, -limit, limit), axis) * pole;
                    }
                }
            }
            along = Mathf.Clamp(along, -alongLimit, alongLimit);
            bend = new ElbowBend { Valid = true, Axis = axis, Pole = pole, Along = along, Radius = radius };
            Provenance state = update ? elbow.State : Provenance.Held;
            return new Point(center + axis * along + pole * radius, state);
        }

        private static Point[,] BuildElbowTrack(Frame[] frames, Point[,] shoulders, double gapLimit)
        {
            var track = new Point[frames.Length, 2];
            for (int side = 0; side < 2; ++side)
            {
                ElbowBend bend = default;
                for (int i = 0; i < frames.Length; ++i)
                {
                    bool sameRound = i > 0 && frames[i - 1].round == frames[i].round;
                    if (!sameRound) bend = default;
                    double delta = sameRound ? frames[i].t - frames[i - 1].t : 0.0;
                    float dt = frames[i].break_before || delta > gapLimit ? 0f : (float)delta;
                    Arm arm = GetArm(frames[i].arms, side);
                    track[i, side] = StabilizeElbow(shoulders[i, side], ReadPoint(arm?.wrist),
                        ReadPoint(arm?.elbow), dt, ref bend);
                }
            }
            return track;
        }

        private static Point SampleDisplayPoint(Point[,] track, int index, int side, Frame next, float amount)
        {
            Point a = track[index, side];
            if (!a.Valid || next == null) return a;
            Point b = track[index + 1, side];
            return b.Valid ? new Point(Vector3.LerpUnclamped(a.Position, b.Position, amount), a.State) : a;
        }

        private static Point ShoulderMarker(Point shoulder) =>
            shoulder.Valid ? new Point(shoulder.Position, Provenance.Measured) : default;

        private static double FindRoundStart(Frame[] frames)
        {
            foreach (Frame frame in frames)
                if (string.Equals(frame.status, "RUNNING", StringComparison.OrdinalIgnoreCase)) return frame.t;
            foreach (Frame frame in frames)
                if (VisibleBird(frame.bird)) return frame.t;
            return frames[0].t;
        }

        private int FrameAt(double time)
        {
            int lower = 0, upper = data.frames.Length;
            while (lower < upper)
            {
                int mid = lower + (upper - lower) / 2;
                if (data.frames[mid].t <= time) lower = mid + 1;
                else upper = mid;
            }
            return Math.Max(0, lower - 1);
        }

        private bool Continuous(Frame a, Frame b) =>
            b != null && a.round == b.round && !b.break_before && b.t > a.t && b.t - a.t <= maxGap;

        private void SelectInitialPlayback()
        {
            for (int i = 0; i < data.events.Length; ++i)
            {
                ReplayEvent entry = data.events[i];
                if (IsMiss(entry) || !IsHit(entry)) continue;
                int frameIndex = FrameAt(entry.t);
                for (int j = frameIndex; j >= 0 && entry.t - data.frames[j].t <= 1.0; --j)
                {
                    Frame frame = data.frames[j];
                    if (frame.round != entry.round) break;
                    if (SampleArm(GetArm(frame.observed, 0), null, 0f).Any ||
                        SampleArm(GetArm(frame.observed, 1), null, 0f).Any ||
                        SampleArm(GetArm(frame.arms, 0), null, 0f).Any ||
                        SampleArm(GetArm(frame.arms, 1), null, 0f).Any)
                    {
                        SelectEvent(i, false);
                        playing = true;
                        return;
                    }
                }
            }

            foreach (Frame frame in data.frames)
            {
                if (!VisibleBird(frame.bird)) continue;
                if (!SampleArm(GetArm(frame.arms, 0), null, 0f).Any &&
                    !SampleArm(GetArm(frame.arms, 1), null, 0f).Any &&
                    !SampleArm(GetArm(frame.observed, 0), null, 0f).Any &&
                    !SampleArm(GetArm(frame.observed, 1), null, 0f).Any) continue;
                clock = frame.t;
                playing = true;
                return;
            }

            clock = wholeStart;
            playing = duration > clock;
        }

        private void SelectEvent(int index, bool atEvent)
        {
            selectedEvent = index;
            includeCalibration = false;
            captionDirty = true;
            Seek(atEvent ? data.events[index].t : WindowStart, pause: atEvent);
        }

        private void SelectWhole(bool calibration)
        {
            selectedEvent = -1;
            includeCalibration = calibration;
            Seek(WindowStart, pause: false);
        }

        private double WholeMinimum => Math.Min(0, data.frames[0].t);
        private double WindowStart => selectedEvent >= 0
            ? Math.Max(WholeMinimum, data.events[selectedEvent].t - 1.0)
            : includeCalibration ? WholeMinimum : wholeStart;
        private double WindowEnd => selectedEvent >= 0 ? Math.Min(duration, data.events[selectedEvent].t + .6) : duration;

        private void Seek(double time, bool pause)
        {
            clock = Math.Min(duration, Math.Max(WholeMinimum, time));
            if (pause) playing = false;
            exactFrame = -1;
            captionDirty = true;
        }

        private void Scrub(float time)
        {
            if (selectedEvent >= 0 && (time < WindowStart - 1e-5 || time > WindowEnd + 1e-5))
                selectedEvent = -1;
            if (selectedEvent < 0 && time < wholeStart) includeCalibration = true;
            Seek(time, pause: true);
        }

        private void Step(int change)
        {
            int index = exactFrame >= 0 ? exactFrame : FrameAt(clock);
            if (change < 0 && data.frames[index].t < clock) change = 0;
            int sought = Mathf.Clamp(index + change, 0, data.frames.Length - 1);
            Scrub((float)data.frames[sought].t);
            clock = data.frames[sought].t;
            exactFrame = sought;
        }

        private void Advance(double elapsed)
        {
            exactFrame = -1;
            double start = WindowStart, end = WindowEnd;
            if (clock < start || clock > end) clock = start;
            double next = clock + elapsed * Speeds[speedIndex];
            if (next <= end)
                clock = next;
            else if (loop && end > start)
                clock = start + (next - start) % (end - start);
            else
            {
                clock = end;
                playing = false;
                captionDirty = true;
            }
        }

        private void TogglePlay()
        {
            if (!playing && clock >= WindowEnd) Seek(WindowStart, pause: false);
            playing = !playing;
            captionDirty = true;
        }

        private void Update()
        {
            Keyboard keyboard = Keyboard.current;
            if (keyboard != null && keyboard.escapeKey.wasPressedThisFrame)
            {
                CloseReplay();
                return;
            }
            if (embedded && Time.unscaledTime >= nextClosePollAt)
            {
                nextClosePollAt = Time.unscaledTime + .1f;
                if (File.Exists(Path.ChangeExtension(replayPath, ".close")))
                {
                    CloseReplay();
                    return;
                }
            }
            UpdateViewport();
            if (data == null) return;
            if (keyboard != null)
            {
                if (keyboard.spaceKey.wasPressedThisFrame) TogglePlay();
                if (keyboard.leftArrowKey.wasPressedThisFrame) Step(-1);
                if (keyboard.rightArrowKey.wasPressedThisFrame) Step(1);
            }
            UpdateOrbit();
            if (playing) Advance(Time.unscaledDeltaTime);
            DrawSample();
            if (captionDirty || Time.unscaledTime >= nextCaptionAt) UpdateCaptions();
        }

        private void BuildCamera()
        {
            var cameraObject = new GameObject("Observation Camera", typeof(Camera), typeof(AudioListener));
            cameraObject.transform.SetParent(transform, false);
            viewCamera = cameraObject.GetComponent<Camera>();
            viewCamera.clearFlags = CameraClearFlags.SolidColor;
            viewCamera.backgroundColor = Hex(0x1C171F);
            viewCamera.orthographic = true;
            viewCamera.nearClipPlane = .015f;
            viewCamera.farClipPlane = 40f;
            viewCamera.allowHDR = false;
            viewCamera.allowMSAA = true;

            var lightObject = new GameObject("Observation Key", typeof(Light));
            lightObject.transform.SetParent(transform, false);
            lightObject.transform.rotation = Quaternion.Euler(35f, -34f, 0f);
            Light key = lightObject.GetComponent<Light>();
            key.type = LightType.Directional;
            key.intensity = 1.25f;
            key.shadows = LightShadows.None;
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = Hex(0x7C91A2);
        }

        private void BuildWorld(List<KindPrefab> configuredBirds)
        {
            litShader = Shader.Find("Universal Render Pipeline/Lit");
            foreach (KindPrefab kind in configuredBirds)
            {
                if (kind == null || kind.prefab == null || string.IsNullOrWhiteSpace(kind.kind) ||
                    birdViews.ContainsKey(kind.kind)) continue;
                float modelRadius = kind.kind switch
                {
                    "red_bird" => .176f,
                    "yellow_bird" => .170f,
                    "blue_bird" => .120f,
                    "black_bird" => .193f,
                    _ => 0f,
                };
                if (modelRadius <= 0f) continue;
                GameObject model = Instantiate(kind.prefab, transform);
                model.SetActive(false);
                birdViews.Add(kind.kind, model.transform);
                birdModelRadii.Add(kind.kind, modelRadius);
                if (litShader == null)
                    litShader = model.GetComponentInChildren<Renderer>(true)?.sharedMaterial?.shader;
            }
            if (litShader == null) litShader = Shader.Find("Standard");

            Bounds bound = MeasureWorld();
            pivot = bound.center;
            distance = Mathf.Clamp(Mathf.Max(bound.size.y * .7f, Mathf.Max(bound.size.x, bound.size.z) * .45f) + .20f,
                .53f, 3.4f);
            BuildGrid(bound);
            Material shoulderMaterial = Surface(Hex(0xBCD0D8), .22f);
            Material rawMaterial = Surface(TextMain, .38f);
            shoulderBand = MakeBone("Shoulder Band", shoulderMaterial);
            rawShoulderBand = MakeBone("Raw Shoulder Band", rawMaterial);
            for (int side = 0; side < 2; ++side)
            {
                Color color = HandColors[side];
                gameArms[side] = MakeArm(side, Surface(color, .30f), Surface(Color.Lerp(color, Panel, .40f), .20f), true);
                rawArms[side] = MakeArm(side, rawMaterial, rawMaterial, false);
            }

            Material contactMaterial = Surface(ContactColor, .58f);
            birdFallback = Shape(PrimitiveType.Sphere, "Bird Center", Surface(Hex(0xF0776B), .22f));
            targetRing = new GameObject("Recorded Collision Radius").transform;
            targetRing.SetParent(transform, false);
            Transform ring = MakeRing("XY", contactMaterial, targetRing);
            ring.localRotation = Quaternion.identity;
            ring = MakeRing("XZ", contactMaterial, targetRing);
            ring.localRotation = Quaternion.Euler(90f, 0f, 0f);
            ring = MakeRing("YZ", contactMaterial, targetRing);
            ring.localRotation = Quaternion.Euler(0f, 90f, 0f);
            contactCenter = Shape(PrimitiveType.Sphere, "Recorded Target Center", contactMaterial);
            contactFist = Shape(PrimitiveType.Sphere, "Recorded Event Fist", contactMaterial);
            contactLink = Shape(PrimitiveType.Cylinder, "Fist to Target Distance", contactMaterial);
            SetCameraPose();
        }

        private Bounds MeasureWorld()
        {
            var xs = new List<float>();
            var ys = new List<float>();
            var zs = new List<float>();
            void Include(Vector3 p)
            {
                xs.Add(p.x);
                ys.Add(p.y);
                zs.Add(p.z);
            }
            foreach (Frame frame in data.frames)
            {
                if (frame.t < wholeStart) continue;
                for (int side = 0; side < 2; ++side)
                {
                    Arm arm = GetArm(frame.arms, side) ?? GetArm(frame.observed, side);
                    if (arm == null) continue;
                    var pose = SampleArm(arm, null, 0f);
                    if (pose.Shoulder.Valid) Include(pose.Shoulder.Position);
                    if (pose.Elbow.Valid) Include(pose.Elbow.Position);
                    if (pose.Wrist.Valid) Include(pose.Wrist.Position);
                    if (pose.Fist.Valid) Include(pose.Fist.Position);
                }
                if (VisibleBird(frame.bird)) Include(ToWorld(frame.bird.p));
            }
            if (xs.Count == 0) return new Bounds(new Vector3(0f, 0f, 1.5f), new Vector3(1f, .6f, 1f));
            xs.Sort();
            ys.Sort();
            zs.Sort();
            int lo = (xs.Count - 1) / 100, hi = xs.Count - 1 - lo;
            var bounds = new Bounds();
            bounds.SetMinMax(new Vector3(xs[lo], ys[lo], zs[lo]), new Vector3(xs[hi], ys[hi], zs[hi]));
            return bounds;
        }

        private void BuildGrid(Bounds bounds)
        {
            float ground = Mathf.Floor((bounds.min.y - .23f) * 10f) * GridSpacing;
            float spanX = Mathf.Clamp(Mathf.Ceil(bounds.size.x + 1.3f), 2f, 7f);
            float spanZ = Mathf.Clamp(Mathf.Ceil(bounds.size.z + 1.3f), 2f, 7f);
            int firstX = Mathf.FloorToInt((pivot.x - spanX / 2f) * 10f);
            int lastX = firstX + Mathf.RoundToInt(spanX * 10f);
            int firstZ = Mathf.FloorToInt((pivot.z - spanZ / 2f) * 10f);
            int lastZ = firstZ + Mathf.RoundToInt(spanZ * 10f);

            Transform floor = Shape(PrimitiveType.Cube, "Reference Plane", Surface(Hex(0x29222E), .25f));
            floor.position = new Vector3((firstX + lastX) * .05f, ground - .012f, (firstZ + lastZ) * .05f);
            floor.localScale = new Vector3(spanX + .02f, .02f, spanZ + .02f);

            for (int major = 0; major <= 1; ++major)
            {
                var vertices = new List<Vector3>();
                var triangles = new List<int>();
                float halfWidth = major == 1 ? .0036f : .0021f;
                void Stripe(float x0, float z0, float x1, float z1)
                {
                    int vertex = vertices.Count;
                    vertices.Add(new Vector3(x0, ground, z0));
                    vertices.Add(new Vector3(x0, ground, z1));
                    vertices.Add(new Vector3(x1, ground, z1));
                    vertices.Add(new Vector3(x1, ground, z0));
                    triangles.Add(vertex);
                    triangles.Add(vertex + 1);
                    triangles.Add(vertex + 2);
                    triangles.Add(vertex);
                    triangles.Add(vertex + 2);
                    triangles.Add(vertex + 3);
                }
                for (int x = firstX; x <= lastX; ++x)
                    if ((x % 5 == 0) == (major == 1))
                        Stripe(x * GridSpacing - halfWidth, firstZ * GridSpacing,
                            x * GridSpacing + halfWidth, lastZ * GridSpacing);
                for (int z = firstZ; z <= lastZ; ++z)
                    if ((z % 5 == 0) == (major == 1))
                        Stripe(firstX * GridSpacing, z * GridSpacing - halfWidth,
                            lastX * GridSpacing, z * GridSpacing + halfWidth);
                var grid = new GameObject(major == 1 ? "50 cm Grid" : "10 cm Grid", typeof(MeshFilter), typeof(MeshRenderer));
                grid.transform.SetParent(transform, false);
                var mesh = new Mesh { name = grid.name };
                mesh.SetVertices(vertices);
                mesh.SetTriangles(triangles, 0);
                mesh.RecalculateNormals();
                grid.GetComponent<MeshFilter>().sharedMesh = mesh;
                Renderer renderer = grid.GetComponent<Renderer>();
                renderer.sharedMaterial = Surface(major == 1 ? Hex(0x675864) : Hex(0x433746), .34f);
                renderer.shadowCastingMode = ShadowCastingMode.Off;
            }

            Material scaleMaterial = Surface(Accent, .45f);
            float scaleX = Mathf.Round(pivot.x * 10f) * GridSpacing - .25f;
            float scaleZ = Mathf.Round(pivot.z * 10f) * GridSpacing - .59f;
            Vector3 a = new Vector3(scaleX, ground + .015f, scaleZ);
            Vector3 b = a + Vector3.right * .5f;
            PositionRod(Shape(PrimitiveType.Cylinder, "Half-meter Scale", scaleMaterial), a, b, .006f);
            for (int i = 0; i <= 5; ++i)
            {
                Vector3 point = a + Vector3.right * (i * GridSpacing);
                float height = i == 0 || i == 5 ? .038f : .024f;
                PositionRod(Shape(PrimitiveType.Cylinder, "Scale Tick", scaleMaterial), point, point + Vector3.up * height, .004f);
            }
            scaleLabelPoint = (a + b) * .5f + Vector3.up * .063f;
        }

        private static Mesh ringMesh;

        private Transform MakeRing(string name, Material material, Transform parent)
        {
            if (ringMesh == null)
            {
                const int sides = 40, tube = 6;
                var vertices = new Vector3[sides * tube];
                var triangles = new int[sides * tube * 6];
                for (int i = 0; i < sides; ++i)
                {
                    float azimuth = i * 2f * Mathf.PI / sides;
                    Vector3 radial = new Vector3(Mathf.Cos(azimuth), Mathf.Sin(azimuth), 0f);
                    for (int j = 0; j < tube; ++j)
                    {
                        float angle = j * 2f * Mathf.PI / tube;
                        int index = i * tube + j;
                        vertices[index] = radial * (1f + .055f * Mathf.Cos(angle)) +
                            Vector3.forward * (.055f * Mathf.Sin(angle));
                        int across = ((i + 1) % sides) * tube + j;
                        int next = i * tube + (j + 1) % tube;
                        int diagonal = ((i + 1) % sides) * tube + (j + 1) % tube;
                        int t = index * 6;
                        triangles[t] = index;
                        triangles[t + 1] = across;
                        triangles[t + 2] = next;
                        triangles[t + 3] = next;
                        triangles[t + 4] = across;
                        triangles[t + 5] = diagonal;
                    }
                }
                ringMesh = new Mesh { name = "Tracking Ring", vertices = vertices, triangles = triangles };
                ringMesh.RecalculateNormals();
            }
            var go = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer));
            go.transform.SetParent(parent, false);
            go.GetComponent<MeshFilter>().sharedMesh = ringMesh;
            var renderer = go.GetComponent<Renderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            return go.transform;
        }

        private Material Surface(Color color, float emission)
        {
            var material = new Material(litShader);
            if (material.HasProperty("_BaseColor")) material.SetColor("_BaseColor", color);
            else material.color = color;
            if (material.HasProperty("_EmissionColor"))
            {
                material.EnableKeyword("_EMISSION");
                material.SetColor("_EmissionColor", color * emission);
            }
            if (material.HasProperty("_Smoothness")) material.SetFloat("_Smoothness", .26f);
            materials.Add(material);
            return material;
        }

        private Transform Shape(PrimitiveType shape, string label, Material material)
        {
            GameObject go = GameObject.CreatePrimitive(shape);
            go.name = label;
            go.transform.SetParent(transform, false);
            Destroy(go.GetComponent<Collider>());
            Renderer renderer = go.GetComponent<Renderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            return go.transform;
        }

        private ArmView MakeArm(int side, Material bright, Material muted, bool trailEnabled)
        {
            string label = side == 0 ? "Left" : "Right";
            var arm = new ArmView { Material = bright, MutedMaterial = muted };
            for (int i = 0; i < arm.Joints.Length; ++i)
            {
                arm.Joints[i] = Shape(i == 3 ? PrimitiveType.Cube : PrimitiveType.Sphere, label + " Joint", bright);
                arm.Rings[i] = MakeRing(label + " Hollow Joint", muted, transform);
            }
            for (int i = 0; i < arm.Bones.Length; ++i)
                arm.Bones[i] = MakeBone(label + " Bone", bright);
            if (!trailEnabled) return arm;
            var trail = new GameObject(label + " Fist History", typeof(LineRenderer));
            trail.transform.SetParent(transform, false);
            arm.Trail = trail.GetComponent<LineRenderer>();
            arm.Trail.sharedMaterial = bright;
            arm.Trail.shadowCastingMode = ShadowCastingMode.Off;
            arm.Trail.startWidth = .002f;
            arm.Trail.endWidth = .013f;
            arm.Trail.numCornerVertices = 2;
            arm.Trail.numCapVertices = 3;
            arm.Trail.useWorldSpace = true;
            return arm;
        }

        private Bone MakeBone(string label, Material material)
        {
            var bone = new Bone { Solid = Shape(PrimitiveType.Cylinder, label, material) };
            for (int i = 0; i < bone.Dashes.Length; ++i)
                bone.Dashes[i] = Shape(PrimitiveType.Cylinder, label + " Dash", material);
            return bone;
        }

        private static void Visible(Transform shape, bool value)
        {
            if (shape.gameObject.activeSelf != value) shape.gameObject.SetActive(value);
        }

        private static void PositionRod(Transform shape, Vector3 a, Vector3 b, float diameter)
        {
            Vector3 delta = b - a;
            shape.position = (a + b) * .5f;
            shape.rotation = Quaternion.FromToRotation(Vector3.up, delta);
            shape.localScale = new Vector3(diameter, delta.magnitude * .5f, diameter);
        }

        private static void DrawBone(Bone bone, Point a, Point b, float width)
        {
            bool valid = a.Valid && b.Valid && (b.Position - a.Position).sqrMagnitude > 1e-8f;
            bool broken = valid && (a.State != Provenance.Measured || b.State != Provenance.Measured);
            Visible(bone.Solid, valid && !broken);
            if (valid && !broken) PositionRod(bone.Solid, a.Position, b.Position, width);
            for (int i = 0; i < bone.Dashes.Length; ++i)
            {
                Transform dash = bone.Dashes[i];
                Visible(dash, broken);
                if (!broken) continue;
                float start = i / (float)bone.Dashes.Length;
                float end = (i + .57f) / bone.Dashes.Length;
                PositionRod(dash, Vector3.LerpUnclamped(a.Position, b.Position, start),
                    Vector3.LerpUnclamped(a.Position, b.Position, end), width * .60f);
            }
        }

        private void DrawJoint(ArmView view, int index, Point point, float size, bool raw)
        {
            bool hollow = point.Valid && (raw || point.State == Provenance.Held);
            Transform sphere = view.Joints[index], ring = view.Rings[index];
            Visible(sphere, point.Valid && !hollow);
            Visible(ring, hollow);
            if (hollow)
            {
                ring.position = point.Position;
                ring.rotation = viewCamera.transform.rotation;
                ring.localScale = Vector3.one * size * .65f;
            }
            else if (point.Valid)
            {
                sphere.position = point.Position;
                sphere.localScale = Vector3.one * size;
                if (index == 3) sphere.rotation = Quaternion.Euler(35f, 35f, 20f);
                Renderer renderer = sphere.GetComponent<Renderer>();
                Material material = point.State == Provenance.Measured ? view.Material : view.MutedMaterial;
                if (renderer.sharedMaterial != material) renderer.sharedMaterial = material;
            }
        }

        private void DrawArm(ArmView view, Pose pose, bool raw)
        {
            Point shoulder = raw ? pose.Shoulder : ShoulderMarker(pose.Shoulder);
            DrawJoint(view, 0, shoulder, .056f, raw);
            DrawJoint(view, 1, pose.Elbow, .048f, raw);
            DrawJoint(view, 2, pose.Wrist, .038f, raw);
            DrawJoint(view, 3, pose.Fist, .042f, raw);
            DrawBone(view.Bones[0], shoulder, pose.Elbow, raw ? .008f : .027f);
            DrawBone(view.Bones[1], pose.Elbow, pose.Wrist, raw ? .007f : .023f);
            DrawBone(view.Bones[2], pose.Wrist, pose.Fist, raw ? .006f : .011f);
            if (view.Tag != null)
                ProjectLabel(view.Tag, pose.Shoulder.Position + Vector3.up * .062f, pose.Shoulder.Valid);
        }

        private void DrawSample()
        {
            shownIndex = exactFrame >= 0 ? exactFrame : FrameAt(clock);
            Frame a = data.frames[shownIndex];
            Frame b = shownIndex + 1 < data.frames.Length ? data.frames[shownIndex + 1] : null;
            bool between = exactFrame < 0 && clock > a.t + 1e-7;
            gap = clock < a.t - 1e-7 || (between && b != null && !Continuous(a, b)) ||
                (b == null && clock - a.t > maxGap);
            float amount = between && !gap && b != null ? (float)((clock - a.t) / (b.t - a.t)) : 0f;
            if (!between || gap) b = null;
            Pose rawLeft = default, rawRight = default;
            for (int side = 0; side < 2; ++side)
            {
                sampled[side] = gap ? default : SampleArm(GetArm(a.arms, side), GetArm(b?.arms, side), amount);
                if (clock >= a.t - 1e-7)
                    sampled[side].Shoulder = SampleDisplayPoint(shoulderTrack, shownIndex, side, b, amount);
                if (!gap)
                    sampled[side].Elbow = SampleDisplayPoint(elbowTrack, shownIndex, side, b, amount);
                Pose raw = !showRaw || gap ? default : SampleArm(GetArm(a.observed, side), GetArm(b?.observed, side), amount);
                if (side == 0) rawLeft = raw;
                else rawRight = raw;
                DrawArm(gameArms[side], sampled[side], false);
                DrawArm(rawArms[side], raw, true);
                DrawTrail(side);
            }
            DrawBone(shoulderBand, ShoulderMarker(sampled[0].Shoulder), ShoulderMarker(sampled[1].Shoulder), .022f);
            DrawBone(rawShoulderBand, rawLeft.Shoulder, rawRight.Shoulder, .0065f);
            ProjectLabel(scaleTag, scaleLabelPoint, true);
            DrawTarget(a, b, amount);
            if (timeline != null) timeline.SetValueWithoutNotify((float)clock);
        }

        private void DrawTrail(int side)
        {
            LineRenderer line = gameArms[side].Trail;
            Point tip = sampled[side].Fist;
            int count = 0;
            if (showTrail && tip.Valid && !gap && tip.State != Provenance.Held)
            {
                trailPoints[count++] = tip.Position;
                int index = shownIndex;
                if (Math.Abs(data.frames[index].t - clock) <= 1e-7) --index;
                for (; index >= 0 && count < TrailCapacity; --index)
                {
                    Frame older = data.frames[index];
                    if (clock - older.t > TrailSeconds) break;
                    if (index < shownIndex && !Continuous(older, data.frames[index + 1])) break;
                    Point previous = ReadPoint(GetArm(older.arms, side)?.fist);
                    if (!previous.Valid || previous.State != tip.State) break;
                    trailPoints[count++] = previous.Position;
                }
            }
            line.enabled = count > 1;
            if (!line.enabled) return;
            line.positionCount = count;
            for (int i = 0; i < count; ++i) line.SetPosition(i, trailPoints[count - i - 1]);
        }

        private static bool IsMiss(ReplayEvent entry) => entry.kind.IndexOf("miss", StringComparison.OrdinalIgnoreCase) >= 0;
        private static bool IsHit(ReplayEvent entry) => entry.kind.IndexOf("hit", StringComparison.OrdinalIgnoreCase) >= 0;
        private static bool IsBomb(ReplayEvent entry) => entry.kind.IndexOf("bomb", StringComparison.OrdinalIgnoreCase) >= 0;

        private int FindDisplayedEvent(int round)
        {
            // At pause this is a precise anchor. During playback retain the hit overlay
            // briefly so a contact between two source frames can still be seen.
            int lo = 0, hi = data.events.Length;
            double epsilon = playing ? .001 : .0001;
            while (lo < hi)
            {
                int mid = lo + (hi - lo) / 2;
                if (data.events[mid].t <= clock + epsilon) lo = mid + 1;
                else hi = mid;
            }
            for (int i = lo - 1; i >= 0; --i)
            {
                ReplayEvent entry = data.events[i];
                double window = playing && !IsMiss(entry) ? .105 : .0001;
                if (clock - entry.t > .106) break;
                if (entry.round != round && i != selectedEvent) continue;
                if ((selectedEvent < 0 || i == selectedEvent) && Math.Abs(clock - entry.t) <= window) return i;
            }
            return -1;
        }

        private void DrawTarget(Frame source, Frame next, float amount)
        {
            int previousEvent = displayedEvent;
            displayedEvent = FindDisplayedEvent(source.round);
            if (previousEvent != displayedEvent) captionDirty = true;
            ReplayEvent entry = displayedEvent >= 0 ? data.events[displayedEvent] : null;
            Bird bird = !gap && VisibleBird(source.bird) ? source.bird : null;
            float radius = bird?.radius ?? 0f;
            string kind = bird?.kind;
            Vector3 center = bird != null ? ToWorld(bird.p) : default;
            if (bird != null)
            {
                hits.TryGetValue((source.round, bird.id), out ReplayEvent hit);
                if (hit != null && clock >= hit.t)
                    bird = null;
                else if (next != null && VisibleBird(next.bird) && next.bird.id == bird.id)
                    center = Vector3.LerpUnclamped(center, ToWorld(next.bird.p), amount);
                else if (next != null && hit != null && hit.t > source.t && hit.t <= next.t && HasPosition(hit.position))
                    center = Vector3.LerpUnclamped(center, ToWorld(hit.position), (float)((clock - source.t) / (hit.t - source.t)));
            }

            bool haveCenter = entry != null && HasPosition(entry.position);
            bool haveFist = entry != null && HasPosition(entry.fist);
            Vector3 fist = haveFist ? ToWorld(entry.fist) : default;
            if (haveCenter)
            {
                center = ToWorld(entry.position);
                targets.TryGetValue((entry.round, entry.target_id), out Bird eventBird);
                radius = entry.radius > 0f ? entry.radius : eventBird?.radius ?? 0f;
            }

            Transform visual = null;
            if (!haveCenter && bird != null)
            {
                kind = kind switch
                {
                    "red" => "red_bird",
                    "yellow" => "yellow_bird",
                    "blue" => "blue_bird",
                    "bomb" or "black" => "black_bird",
                    _ => kind,
                };
                if (kind != null && birdViews.TryGetValue(kind, out visual))
                    visual.localScale = Vector3.one * (radius / birdModelRadii[kind]);
                else
                {
                    visual = birdFallback;
                    visual.localScale = Vector3.one * radius * 2f;
                }
                visual.position = center;
                Vector3 facing = viewCamera.transform.position - center;
                facing.y = 0f;
                if (facing.sqrMagnitude > 1e-5f) visual.rotation = Quaternion.LookRotation(facing);
            }
            if (activeBird != null && activeBird != visual) Visible(activeBird, false);
            activeBird = visual;
            if (activeBird != null) Visible(activeBird, true);
            if (activeBird != birdFallback) Visible(birdFallback, false);
            Visible(targetRing, haveCenter && radius > 0f);
            if (haveCenter && radius > 0f)
            {
                targetRing.position = center;
                targetRing.localScale = Vector3.one * radius;
            }
            Visible(contactCenter, haveCenter);
            if (haveCenter)
            {
                contactCenter.position = center;
                contactCenter.localScale = Vector3.one * .022f;
            }
            Visible(contactFist, haveFist);
            Visible(contactLink, haveCenter && haveFist && Vector3.Distance(center, fist) > .004f);
            if (haveFist)
            {
                contactFist.position = fist;
                contactFist.localScale = Vector3.one * .035f;
            }
            if (contactLink.gameObject.activeSelf) PositionRod(contactLink, fist, center, .008f);
        }

        private void UpdateViewport()
        {
            if (cameraWidth == Screen.width && cameraHeight == Screen.height) return;
            cameraWidth = Screen.width;
            cameraHeight = Screen.height;
            float scale = Mathf.Min(cameraHeight / 720f, cameraWidth / 1120f);
            canvas.scaleFactor = scale;
            if (data == null) return;
            float right = Mathf.Clamp01(SidebarWidth * scale / Mathf.Max(cameraWidth, 1));
            float bottom = (FooterHeight + LegendHeight) * scale / cameraHeight;
            viewCamera.rect = new Rect(0f, bottom, 1f - right, 1f - bottom - HeaderHeight * scale / cameraHeight);
            viewCamera.aspect = viewCamera.pixelWidth / (float)Mathf.Max(1, viewCamera.pixelHeight);
            SetCameraPose();
        }

        private void SetCameraPose()
        {
            if (viewCamera == null) return;
            Quaternion direction = Quaternion.Euler(pitch, yaw, 0f);
            viewCamera.transform.SetPositionAndRotation(pivot - direction * Vector3.forward * 6f, direction);
            viewCamera.orthographicSize = distance * zoom * Mathf.Max(1f, 1.32f / viewCamera.aspect);
        }

        private void Preset(int index)
        {
            presetIndex = index;
            switch (index)
            {
                case 0: yaw = -28f; pitch = 30f; zoom = 1f; break;
                case 1: yaw = 0f; pitch = 0f; break;
                case 2: yaw = -90f; pitch = 0f; break;
                case 3: yaw = 0f; pitch = 90f; break;
            }
            captionDirty = true;
            SetCameraPose();
        }

        private void UpdateOrbit()
        {
            Mouse pointer = Mouse.current;
            if (pointer == null) return;
            Vector2 position = pointer.position.ReadValue();
            bool inside = viewCamera.pixelRect.Contains(position);
            bool overControl = EventSystem.current != null && EventSystem.current.IsPointerOverGameObject();
            if ((pointer.leftButton.wasPressedThisFrame || pointer.rightButton.wasPressedThisFrame) && inside && !overControl)
            {
                orbiting = true;
                lastPointer = position;
            }
            if (!pointer.leftButton.isPressed && !pointer.rightButton.isPressed) orbiting = false;
            if (orbiting)
            {
                Vector2 movement = position - (Vector2)lastPointer;
                if (movement.sqrMagnitude > .01f)
                {
                    yaw = Mathf.Repeat(yaw + movement.x * .22f, 360f);
                    pitch = Mathf.Clamp(pitch - movement.y * .19f, -12f, 90f);
                    presetIndex = -1;
                    captionDirty = true;
                    SetCameraPose();
                }
                lastPointer = position;
            }
            float scroll = pointer.scroll.ReadValue().y;
            if (scroll != 0f && inside && !overControl)
            {
                zoom = Mathf.Clamp(zoom * Mathf.Exp(-scroll * .0013f), .37f, 2.5f);
                SetCameraPose();
            }
        }

        private void ProjectLabel(Text label, Vector3 point, bool visible)
        {
            if (label == null) return;
            Vector3 screen = viewCamera.WorldToScreenPoint(point);
            visible = visible && screen.z > 0f && viewCamera.pixelRect.Contains(screen);
            label.enabled = visible;
            if (visible && RectTransformUtility.ScreenPointToLocalPointInRectangle(canvasRect, screen, null, out Vector2 local))
                label.rectTransform.anchoredPosition = local;
        }

        private void BuildUi(bool waiting = false)
        {
            if (font == null)
                font = Font.CreateDynamicFontFromOSFont(new[] { "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial" }, 42);
            if (font == null) font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            var ui = new GameObject("Replay UI", typeof(RectTransform), typeof(Canvas), typeof(GraphicRaycaster));
            ui.transform.SetParent(transform, false);
            canvas = ui.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 30;
            canvasRect = (RectTransform)ui.transform;

            if (data == null)
            {
                RectTransform background = NewRect("Load Error Background", canvasRect);
                SetRect(background, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero);
                Paint(background, Page);
            }

            RectTransform header = NewRect("Header", canvasRect);
            SetRect(header, new Vector2(0f, 1f), Vector2.one, new Vector2(0f, -HeaderHeight), Vector2.zero);
            Paint(header, Page);
            Block(header, "Header Accent", Accent, 24, 17, 20, 2);
            Label(header, "愤怒的群友", 13, TextMuted, 54, 6, 160, 24);
            Label(header, "三维动作复盘", 27, TextMain, 24, 29, 360, 36).fontStyle = FontStyle.Bold;
            HorizontalRule(header, "Header Rule", HeaderHeight - 1f);
            var close = ActionButton(header, "返回  Esc", CloseReplay, 0, 18, 114, 36);
            SetRect((RectTransform)close.transform, Vector2.one, Vector2.one,
                new Vector2(-138f, -54f), new Vector2(-24f, -18f));

            if (data == null)
            {
                Label(canvasRect, waiting ? "正在整理三维骨架" : "无法打开回放",
                    26, TextMain, 24, 97, 500, 36).fontStyle = FontStyle.Bold;
                var empty = Label(canvasRect, waiting ? "正在读取源帧与命中时刻…" : loadError,
                    16, TextMuted, 24, 143, 880, 155, TextAnchor.UpperLeft);
                empty.verticalOverflow = VerticalWrapMode.Overflow;
                UpdateViewport();
                return;
            }

            scaleTag = WorldLabel("50 cm", Accent, 14, 76);
            gameArms[0].Tag = WorldLabel("L", LeftColor, 21, 34);
            gameArms[1].Tag = WorldLabel("R", RightColor, 21, 34);
            BuildCameraControls();
            BuildTrackingLegend();
            BuildEventPanel();
            BuildPlaybackControls();
            UpdateViewport();
        }

        private void BuildEventPanel()
        {
            var sidebar = NewRect("Event Panel", canvasRect);
            SetRect(sidebar, new Vector2(1f, 0f), Vector2.one, new Vector2(-SidebarWidth, FooterHeight),
                new Vector2(0f, -HeaderHeight));
            Paint(sidebar, Panel);
            var edge = NewRect("Event Panel Rule", sidebar);
            SetRect(edge, Vector2.zero, Vector2.up, Vector2.zero, Vector2.right);
            Paint(edge, Rule);
            Label(sidebar, "目标片段", 23, TextMain, 18, 12, 172, 34).fontStyle = FontStyle.Bold;
            Label(sidebar, $"{data.events.Length} 个事件", 14, TextMuted, 210, 12, 124, 34, TextAnchor.MiddleRight);
            Label(sidebar, "结局 / 目标", 13, TextMuted, 30, 48, 130, 20);
            Label(sidebar, "时刻", 13, TextMuted, 159, 48, 83, 20, TextAnchor.MiddleRight);
            Label(sidebar, "手别", 13, TextMuted, 260, 48, 62, 20, TextAnchor.MiddleRight);
            BuildEventList(sidebar);
            Block(sidebar, "Event Detail Background", Page, 18, 260, 316, 258);
            Block(sidebar, "Event Detail Accent", Accent, 30, 275, 17, 2);
            Label(sidebar, "所选片段", 14, Accent, 56, 267, 130, 22);
            eventTitle = Label(sidebar, "", 22, TextMain, 30, 294, 182, 32);
            eventTitle.fontStyle = FontStyle.Bold;
            eventTime = Label(sidebar, "", 16, Accent, 212, 294, 110, 32, TextAnchor.MiddleRight);
            eventNote = Label(sidebar, "", 14, TextMuted, 30, 332, 292, 56, TextAnchor.UpperLeft);
            eventNote.lineSpacing = 1.14f;
            Block(sidebar, "Event Detail Rule", Rule, 30, 393, 292, 1);
            scoreTitle = Label(sidebar, "", 16, TextMain, 30, 398, 292, 27);
            scoreTitle.fontStyle = FontStyle.Bold;
            formText = Label(sidebar, "", 14, TextMuted, 30, 425, 292, 60, TextAnchor.UpperLeft);
            formText.lineSpacing = 1.06f;
            curveButton = ActionButton(sidebar, "查看动作曲线", ToggleCurve, 30, 486, 152, 27);
            curveButton.gameObject.SetActive(false);
            BuildCurvePanel();
        }

        private void BuildCurvePanel()
        {
            curvePanel = NewRect("Strike Curve Panel", canvasRect);
            SetRect(curvePanel, Vector2.zero, Vector2.zero, new Vector2(ViewInset, FooterHeight + LegendHeight + 14),
                new Vector2(ViewInset + 426, FooterHeight + LegendHeight + 234));
            Paint(curvePanel, Panel);
            HorizontalRule(curvePanel, "Curve Panel Rule", 0);

            curveMetrics = new Button[3];
            curveMetrics[0] = ActionButton(curvePanel, "肘角", () => SetCurveMetric(0), 14, 10, 64, 29);
            curveMetrics[1] = ActionButton(curvePanel, "肘部高度", () => SetCurveMetric(1), 84, 10, 90, 29);
            curveMetrics[2] = ActionButton(curvePanel, "拳心偏移", () => SetCurveMetric(2), 180, 10, 90, 29);
            ActionButton(curvePanel, "关闭", ToggleCurve, 356, 10, 56, 29);

            curveMeasure = Label(curvePanel, "", 14, TextMain, 14, 45, 398, 24);
            curveArea = NewRect("Pre-impact Graph", curvePanel);
            Place(curveArea, 56, 76, 340, 90);
            Paint(curveArea, Page).raycastTarget = true;
            var click = curveArea.gameObject.AddComponent<EventTrigger>();
            var seek = new EventTrigger.Entry { eventID = EventTriggerType.PointerClick };
            seek.callback.AddListener(value => SeekCurve((PointerEventData)value));
            click.triggers.Add(seek);

            Block(curveArea, "Top Grid", Rule, 0, 0, 340, 1);
            Block(curveArea, "Mid Grid", Rule, 0, 45, 340, 1);
            Block(curveArea, "Bottom Grid", Rule, 0, 89, 340, 1);
            curveOnset = Block(curveArea, "Estimated Onset", TextMuted, 0, 0, 1, 90);
            var plot = NewRect("Curve Samples", curveArea);
            SetRect(plot, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero);
            curveGraph = plot.gameObject.AddComponent<StrikeCurveGraphic>();
            curveGraph.raycastTarget = false;
            curveCursor = Block(curveArea, "Replay Cursor", Accent, 0, 0, 2, 90).rectTransform;

            curveMin = Label(curvePanel, "", 13, TextMuted, 6, 150, 45, 20, TextAnchor.MiddleRight);
            curveMax = Label(curvePanel, "", 13, TextMuted, 6, 68, 45, 20, TextAnchor.MiddleRight);
            curveStart = Label(curvePanel, "", 13, TextMuted, 56, 168, 110, 21);
            Label(curvePanel, "命中", 13, Accent, 340, 168, 56, 21, TextAnchor.MiddleRight);
            curveState = Label(curvePanel, "", 13, TextMuted, 14, 191, 398, 23);
            curvePanel.gameObject.SetActive(false);
        }

        private void ToggleCurve()
        {
            curvePanel.gameObject.SetActive(!curvePanel.gameObject.activeSelf);
            DescribeCurve(selectedEvent >= 0 ? data.events[selectedEvent] : null);
        }

        private void SetCurveMetric(int metric)
        {
            curveMetric = metric;
            DescribeCurve(selectedEvent >= 0 ? data.events[selectedEvent] : null);
        }

        private void SeekCurve(PointerEventData pointer)
        {
            if (selectedEvent < 0 || pointer.button != PointerEventData.InputButton.Left ||
                !RectTransformUtility.ScreenPointToLocalPointInRectangle(curveArea, pointer.position, null, out var position))
                return;
            float x = Mathf.InverseLerp(curveArea.rect.xMin, curveArea.rect.xMax, position.x);
            Seek(Math.Max(WindowStart, data.events[selectedEvent].t - (1f - x) * curveBefore), pause: true);
        }

        private void DescribeCurve(ReplayEvent entry)
        {
            Curve curve = entry?.form?.curve;
            bool available = curve != null && (curve.angles?.Length > 0 || curve.heights?.Length > 0 || curve.deviations?.Length > 0);
            curveButton.gameObject.SetActive(available);
            if (!available)
            {
                curvePanel.gameObject.SetActive(false);
                return;
            }
            bool shown = curvePanel.gameObject.activeSelf;
            curveButton.GetComponentInChildren<Text>().text = shown ? "收起动作曲线" : "查看动作曲线";
            SetButtonState(curveButton, shown);
            if (!shown) return;

            var points = curveMetric switch { 1 => curve.heights, 2 => curve.deviations, _ => curve.angles };
            var scores = entry.form.subscores;
            float subscore = scores == null ? -1f : curveMetric switch
            {
                1 => scores.elbow_height,
                2 => scores.fist_trajectory,
                _ => scores.elbow_angle,
            };
            string measurement = curveMetric switch
            {
                1 => "肘相对肩的高度（上臂长度 %）",
                2 => "拳心侧向偏移（可达距离 %）",
                _ => "命中前肘内角（°）",
            };
            curveMeasure.text = subscore >= 0f ? $"{measurement}    {subscore:0}/100" : measurement;
            for (int i = 0; i < curveMetrics.Length; ++i)
                SetButtonState(curveMetrics[i], i == curveMetric);

            bool hasPoints = points != null && points.Length > 0;
            float minimum = 0f, maximum = 1f;
            curveBefore = .60f;
            if (hasPoints)
            {
                minimum = float.PositiveInfinity;
                maximum = float.NegativeInfinity;
                foreach (CurvePoint point in points)
                {
                    minimum = Mathf.Min(minimum, point.value);
                    maximum = Mathf.Max(maximum, point.value);
                    curveBefore = Mathf.Max(curveBefore, point.before_s);
                }
                float step = curveMetric == 0 ? 10f : .1f;
                minimum = Mathf.Floor(minimum / step) * step;
                maximum = Mathf.Max(minimum + step, Mathf.Ceil(maximum / step) * step);
            }
            curveGraph.SetCurve(points, curveBefore, minimum, maximum, entry.hand == "left" ? LeftColor : RightColor);
            float scale = curveMetric == 0 ? 1f : 100f;
            curveMin.text = hasPoints ? (minimum * scale).ToString("0") : "";
            curveMax.text = hasPoints ? (maximum * scale).ToString("0") : "";
            curveStart.text = $"-{curveBefore:0.00} s";
            bool onset = curve.onset_before_s > 0f && curve.onset_before_s <= curveBefore;
            curveOnset.enabled = onset;
            if (onset)
                Place(curveOnset.rectTransform, (1f - curve.onset_before_s / curveBefore) * 340f, 0, 1, 90);
            curveState.text = !hasPoints ? "这次命中缺少该分项的可靠观测" : curveMetric switch
            {
                2 => "标记为评分相位样本    点击图表定位",
                0 when curve.joint_coverage > 0 => $"实测覆盖 {curve.joint_coverage:P0}    断开处为缺测    点击定位",
                _ => onset ? "灰线为推定起手    点击图表定位" : "线段只连接连续观测    点击图表定位",
            };
            UpdateCurveCursor();
        }

        private void UpdateCurveCursor()
        {
            if (curvePanel == null || !curvePanel.gameObject.activeSelf || selectedEvent < 0) return;
            double before = data.events[selectedEvent].t - clock;
            curveCursor.gameObject.SetActive(before >= 0d && before <= curveBefore);
            if (curveCursor.gameObject.activeSelf)
                Place(curveCursor, Mathf.Clamp((1f - (float)before / curveBefore) * 340f, 0, 338), 0, 2, 90);
        }

        private void BuildCameraControls()
        {
            var cameraTools = NewRect("Camera Controls", canvasRect);
            Place(cameraTools, ViewInset, HeaderHeight + 14f, 355, 72);
            Paint(cameraTools, Panel);
            HorizontalRule(cameraTools, "Camera Rule", 0f);
            Label(cameraTools, "视角", 14, TextMuted, 12, 6, 40, 34);
            presetButtons = new Button[4];
            string[] views = { "斜上", "正面", "侧面", "俯视" };
            for (int i = 0; i < views.Length; ++i)
            {
                int index = i;
                presetButtons[i] = ActionButton(cameraTools, views[i], () => Preset(index), 53 + i * 73, 8, 66, 32);
            }
            Label(cameraTools, "拖动旋转    滚轮缩放", 13, TextMuted, 12, 43, 206, 22);
            rawLegend = Label(cameraTools, "白色 原始观测", 13, TextMain, 215, 43, 128, 22, TextAnchor.MiddleRight);
            rawLegend.enabled = false;

            var gridTag = NewRect("Grid Spacing", canvasRect);
            SetRect(gridTag, Vector2.one, Vector2.one, new Vector2(-SidebarWidth - 138f, -HeaderHeight - 46f),
                new Vector2(-SidebarWidth - ViewInset, -HeaderHeight - 14f));
            Paint(gridTag, Panel);
            Label(gridTag, "每格 10 cm", 15, Accent, 0, 0, 120, 32, TextAnchor.MiddleCenter);
        }

        private void BuildTrackingLegend()
        {
            var legend = NewRect("Tracking Legend", canvasRect);
            SetRect(legend, Vector2.zero, new Vector2(1f, 0f), new Vector2(0f, FooterHeight),
                new Vector2(-SidebarWidth, FooterHeight + LegendHeight));
            Paint(legend, Panel);
            HorizontalRule(legend, "Legend Rule", 0f);
            Block(legend, "Left Arm Key", LeftColor, 24, 17, 11, 4);
            Label(legend, "左臂", 14, LeftColor, 42, 0, 48, LegendHeight);
            Block(legend, "Right Arm Key", RightColor, 94, 17, 11, 4);
            Label(legend, "右臂", 14, RightColor, 112, 0, 48, LegendHeight);
            Block(legend, "Legend Separator", Rule, 162, 9, 1, 20);
            Label(legend, "肩肘 稳定显示    虚线 含保持或预测    空心 保持    方块 拳心",
                14, TextMuted, 177, 0, 410, LegendHeight);
        }

        private void BuildPlaybackControls()
        {
            var footer = NewRect("Playback Controls", canvasRect);
            SetRect(footer, Vector2.zero, new Vector2(1f, 0f), Vector2.zero, new Vector2(0f, FooterHeight));
            Paint(footer, Page);
            HorizontalRule(footer, "Playback Rule", 0);
            Label(footer, "时间轴", 15, Accent, 24, 5, 60, 26).fontStyle = FontStyle.Bold;
            frameText = Label(footer, "", 16, TextMain, 94, 5, 520, 26);
            footText = Label(footer, "", 14, TextMuted, 0, 0, 410, 26, TextAnchor.MiddleRight);
            SetRect(footText.rectTransform, Vector2.one, Vector2.one,
                new Vector2(-434f, -31f), new Vector2(-24f, -5f));
            BuildTimeline(footer);
            const float y = 79f, height = 36f;
            playButton = ActionButton(footer, "暂停", TogglePlay, 24, y, 99, height);
            ActionButton(footer, "上一帧", () => Step(-1), 129, y, 69, height);
            ActionButton(footer, "下一帧", () => Step(1), 204, y, 69, height);
            Block(footer, "Transport Separator", Rule, 287, 84, 1, 26);
            wholeButton = ActionButton(footer, "整局", () => SelectWhole(false), 302, y, 59, height);
            calibrationButton = ActionButton(footer, "包括校准", () => SelectWhole(true), 367, y, 87, height);
            jumpButton = ActionButton(footer, "事件时刻", JumpToSelection, 460, y, 87, height);
            Block(footer, "Scope Separator", Rule, 561, 84, 1, 26);
            speedButtons = new Button[Speeds.Length];
            for (int i = 0; i < Speeds.Length; ++i)
            {
                int speed = i;
                speedButtons[i] = ActionButton(footer, SpeedLabels[i], () => { speedIndex = speed; captionDirty = true; },
                    576 + i * 60, y, 54, height);
            }
            Block(footer, "Speed Separator", Rule, 764, 84, 1, 26);
            loopButton = ActionButton(footer, "循环", () => { loop = !loop; captionDirty = true; }, 779, y, 58, height);
            rawButton = ActionButton(footer, "原始观测", () => { showRaw = !showRaw; captionDirty = true; }, 843, y, 91, height);
            trailButton = ActionButton(footer, "拳心尾迹", () => { showTrail = !showTrail; captionDirty = true; }, 940, y, 91, height);
        }

        private void BuildEventList(RectTransform parent)
        {
            RectTransform bounds = NewRect("Scrollable Events", parent);
            Place(bounds, 18, 72, 316, EventListHeight);
            eventScroll = bounds.gameObject.AddComponent<ScrollRect>();
            RectTransform viewport = NewRect("Event Viewport", bounds);
            SetRect(viewport, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero);
            Paint(viewport, Page).raycastTarget = true;
            viewport.gameObject.AddComponent<RectMask2D>();
            RectTransform content = NewRect("Event Rows", viewport);
            int count = data.events.Length;
            content.anchorMin = Vector2.up;
            content.anchorMax = Vector2.one;
            content.pivot = Vector2.up;
            content.anchoredPosition = Vector2.zero;
            content.sizeDelta = new Vector2(0f, Mathf.Max(EventListHeight, count * EventRowHeight));
            eventScroll.content = content;
            eventScroll.viewport = viewport;
            eventScroll.horizontal = false;
            eventScroll.vertical = true;
            eventScroll.movementType = ScrollRect.MovementType.Clamped;
            eventScroll.scrollSensitivity = EventRowHeight;
            eventButtons = new Button[count];
            eventHighlights = new Image[count];
            if (count == 0) Label(content, "这段回放没有目标结局", 15, TextMuted, 12, 7, 290, 34);
            for (int i = 0; i < count; ++i)
            {
                int index = i;
                ReplayEvent entry = data.events[i];
                Button row = ActionButton(content, "", () => SelectEvent(index, true), 0, i * EventRowHeight, 316, 38);
                row.name = $"Target Event {i + 1}";
                eventButtons[i] = row;
                eventHighlights[i] = Block(row.transform, "Selected Event Stripe", Accent, 0, 0, 3, 38);
                eventHighlights[i].enabled = false;
                Label(row.transform, Outcome(entry), 15, IsMiss(entry) ? MissColor : TextMain, 12, 0, 77, 38);
                Label(row.transform, $"#{entry.target_id}", 14, TextMuted, 92, 0, 55, 38);
                Label(row.transform, Timecode(entry.t), 14, TextMain, 145, 0, 79, 38, TextAnchor.MiddleRight);
                Color handColor = entry.hand switch { "left" => LeftColor, "right" => RightColor, _ => TextMuted };
                Label(row.transform, HandLabel(entry.hand), 14, handColor, 238, 0, 66, 38, TextAnchor.MiddleRight);
            }
        }

        private void BuildTimeline(RectTransform parent)
        {
            var track = NewRect("Timeline", parent);
            SetRect(track, Vector2.up, Vector2.one, new Vector2(24f, -69f), new Vector2(-24f, -45f));
            RectTransform bar = NewRect("Timeline Track", track);
            SetRect(bar, new Vector2(0f, .37f), new Vector2(1f, .63f), Vector2.zero, Vector2.zero);
            Paint(bar, Control);
            timelineSelection = NewRect("Loop Interval", bar);
            Paint(timelineSelection, Hex(0x856A59));
            var handleArea = NewRect("Handle Range", track);
            SetRect(handleArea, Vector2.zero, Vector2.one, Vector2.zero, Vector2.zero);
            var handle = NewRect("Playhead", handleArea);
            handle.sizeDelta = new Vector2(8f, -3f);
            Image handleImage = Paint(handle, TextMain);
            timeline = track.gameObject.AddComponent<Slider>();
            timeline.handleRect = handle;
            timeline.targetGraphic = handleImage;
            timeline.minValue = (float)WholeMinimum;
            timeline.maxValue = (float)Math.Max(duration, WholeMinimum + .0001);
            timeline.onValueChanged.AddListener(Scrub);
            Paint(track, Color.clear).raycastTarget = true;

            RectTransform timelineMarkers = NewRect("Timeline Events", parent);
            SetRect(timelineMarkers, Vector2.up, Vector2.one, new Vector2(24f, -48f), new Vector2(-24f, -33f));
            timelineButtons = new Button[data.events.Length];
            for (int i = 0; i < data.events.Length; ++i)
            {
                int index = i;
                ReplayEvent entry = data.events[i];
                var button = ActionButton(timelineMarkers, "", () => SelectEvent(index, true), 0, 0, 11, 18);
                button.name = $"Timeline Event {i + 1}";
                timelineButtons[i] = button;
                float x = Fraction(entry.t);
                SetRect((RectTransform)button.transform, new Vector2(x, 0f), new Vector2(x, 1f),
                    new Vector2(-5f, 1f), new Vector2(5f, -1f));
                TintButton(button, EventMarkerColor(entry));
            }
        }

        private void JumpToSelection()
        {
            if (selectedEvent >= 0) Seek(data.events[selectedEvent].t, pause: true);
        }

        private float Fraction(double t) => Mathf.Clamp01((float)((t - WholeMinimum) / Math.Max(.0001, duration - WholeMinimum)));

        private static string Timecode(double time)
        {
            int millis = (int)Math.Round(Math.Abs(time) * 1000d);
            return (time < 0 ? "−" : "") + $"{millis / 60000:00}:{millis / 1000 % 60:00}.{millis % 1000:000}";
        }

        private static string HandLabel(string hand) => hand switch { "left" => "左手", "right" => "右手", _ => "手别未知" };

        private static string Outcome(ReplayEvent entry)
        {
            if (IsMiss(entry)) return "错过";
            if (IsBomb(entry)) return "碰到炸弹";
            return IsHit(entry) ? "击中" : "记录事件";
        }

        private static Color EventMarkerColor(ReplayEvent entry) => IsMiss(entry) ? Hex(0xB1747C) : Hex(0x978892);

        private static string StatusLabel(string status)
        {
            return status switch
            {
                "CALIBRATING" => "校准",
                "PRACTICE" => "练习",
                "RUNNING" => "实战",
                "PAUSED" => "暂停记录",
                "TRACKING LOST" => "跟踪中断",
                "WAITING FOR CAMERA" => "等待相机",
                "FINISHED" => "结束",
                _ => "录制",
            };
        }

        private void UpdateCaptions()
        {
            bool changed = captionDirty;
            nextCaptionAt = Time.unscaledTime + .08f;
            captionDirty = false;
            Frame frame = data.frames[shownIndex];
            frameText.text = $"{Timecode(clock)}  /  {Timecode(duration)}     第 {frame.round} 局  ·  源帧 {frame.id}";
            footText.color = gap ? MissColor : displayedEvent >= 0 ? Accent : TextMuted;
            footText.text = gap ? "记录间隔过长 · 骨架已隐去" :
                StatusLabel(frame.status) + (displayedEvent >= 0 ? "   ·   " + Outcome(data.events[displayedEvent]) + " #"
                    + data.events[displayedEvent].target_id : "   ·   空格 播放／暂停    ← / → 逐帧");
            UpdateCurveCursor();
            if (!changed) return;

            float start = Fraction(WindowStart), end = Fraction(WindowEnd);
            SetRect(timelineSelection, new Vector2(start, 0f), new Vector2(end, 1f), Vector2.zero, Vector2.zero);
            Text playLabel = playButton.GetComponentInChildren<Text>();
            playLabel.text = playing ? "Ⅱ  暂停" : "▶  播放";
            playLabel.color = Page;
            playLabel.fontStyle = FontStyle.Bold;
            TintButton(playButton, Accent);
            SetButtonState(wholeButton, selectedEvent < 0 && !includeCalibration);
            SetButtonState(calibrationButton, selectedEvent < 0 && includeCalibration);
            SetButtonState(loopButton, loop);
            SetButtonState(trailButton, showTrail);
            SetButtonState(rawButton, showRaw);
            rawLegend.enabled = showRaw;
            jumpButton.interactable = selectedEvent >= 0;
            jumpButton.GetComponentInChildren<Text>().color = selectedEvent >= 0 ? TextMain : TextMuted;
            for (int i = 0; i < presetButtons.Length; ++i) SetButtonState(presetButtons[i], i == presetIndex);
            for (int i = 0; i < speedButtons.Length; ++i) SetButtonState(speedButtons[i], i == speedIndex);
            if (selectedEvent != highlightedEvent)
            {
                HighlightEvent(highlightedEvent, false);
                highlightedEvent = selectedEvent;
                HighlightEvent(highlightedEvent, true);
            }
            DescribeSelection();
        }

        private void HighlightEvent(int index, bool active)
        {
            if (index < 0) return;
            TintButton(eventButtons[index], active ? Selection : Control);
            eventHighlights[index].enabled = active;
            TintButton(timelineButtons[index], active ? Accent : EventMarkerColor(data.events[index]));
            if (!active) return;

            // Keep a timeline-selected event visible even when its row was outside the list.
            float overflow = eventScroll.content.rect.height - EventListHeight;
            if (overflow <= 0f) return;
            float top = eventScroll.content.anchoredPosition.y;
            float rowTop = index * EventRowHeight;
            float newTop = Mathf.Clamp(top, rowTop + EventRowHeight - EventListHeight, rowTop);
            if (Mathf.Abs(newTop - top) <= .01f) return;
            eventScroll.StopMovement();
            eventScroll.verticalNormalizedPosition = 1f - Mathf.Clamp01(newTop / overflow);
        }

        private void DescribeSelection()
        {
            if (selectedEvent < 0)
            {
                eventTitle.text = "整局回放";
                eventTitle.color = TextMain;
                eventTime.text = "";
                eventNote.text = "选择目标片段查看记录的接触或最近接近时刻。";
                scoreTitle.text = "";
                formText.text = "";
                DescribeCurve(null);
                return;
            }
            ReplayEvent entry = data.events[selectedEvent];
            eventTitle.text = $"{Outcome(entry)}  #{entry.target_id}";
            eventTitle.color = IsMiss(entry) ? MissColor : TextMain;
            eventTime.text = Timecode(entry.t);
            string note = $"第 {entry.round} 局  ·  {HandLabel(entry.hand)}";
            if (HasPosition(entry.position) && HasPosition(entry.fist))
                note += $"\n拳心与鸟心相距 {Vector3.Distance(ToWorld(entry.position), ToWorld(entry.fist)) * 100f:0.0} cm";
            else if (HasPosition(entry.position))
                note += "\n记录缺少可对齐的拳心";
            note += IsMiss(entry) ? "\n锚点为最近一次有效接近" : $"\n片段范围  前 {entry.t - WindowStart:0.0} s  /  后 {WindowEnd - entry.t:0.0} s";
            eventNote.text = note;

            string score = "", detail = "";
            Form form = entry.form;
            if (form != null)
            {
                if (form.eligible && form.quality_score >= 0)
                    score = form.status == "reference_similarity"
                        ? $"个人示范相似度 {form.quality_score}/100"
                        : form.status == "game_scored" ? $"动作评分 {form.quality_score}/100"
                        : $"动作评分 {form.quality_score}/100    加分 +{form.bonus}";
                else if (form.status == "descriptive")
                    score = "动作观察";
                else
                    score = "动作评分 · " + ScoreReason(form.reason);
                if (form.coverage > 0f || form.reason == "insufficient_coverage")
                    detail += $"\n实测覆盖率 {form.coverage:P0}";
                if (form.elbow_angle_deg?.Length > 0) detail += "\n肘角 " + Range(form.elbow_angle_deg, 1f, "°");
                if (form.elbow_height_ratio?.Length > 0) detail += "   肘高比 " + Range(form.elbow_height_ratio, 100f, "%");
                if (form.path_deviation_ratio?.Length > 0) detail += "\n拳心轨迹偏移 " + Range(form.path_deviation_ratio, 100f, "%");
            }
            else if (IsHit(entry) && !IsBomb(entry))
                score = "动作评分 · 缺少评分记录";
            scoreTitle.text = score;
            formText.text = detail.TrimStart('\n');
            DescribeCurve(entry);
        }

        private static string Range(float[] values, float scale, string unit)
        {
            float min = float.PositiveInfinity, max = float.NegativeInfinity;
            foreach (float value in values)
            {
                if (!Finite(value)) continue;
                min = Mathf.Min(min, value);
                max = Mathf.Max(max, value);
            }
            if (!Finite(min)) return "—";
            return Mathf.Abs(max - min) * scale < .5f
                ? $"{min * scale:0}{unit}" : $"{min * scale:0}–{max * scale:0}{unit}";
        }

        private static string ScoreReason(string reason) => reason switch
        {
            "disabled" or "off" => "本局关闭评分",
            "missing_hand" or "invalid_hand" => "缺少手别",
            "body_up_unavailable" => "缺少已标定的身体竖直方向",
            "missing_calibration" => "缺少本局动作校准",
            "insufficient_data" or "coverage" or "insufficient_coverage" => "原始观测不足",
            "no_strike" or "no_strike_onset" or "onset_missing" => "起手证据不足",
            _ => "可评分的原始观测不足",
        };

        private static Color Hex(uint rgb) => new Color32((byte)(rgb >> 16), (byte)(rgb >> 8), (byte)rgb, 255);

        private static RectTransform NewRect(string name, Transform parent)
        {
            var go = new GameObject(name, typeof(RectTransform));
            go.transform.SetParent(parent, false);
            return (RectTransform)go.transform;
        }

        private static void Place(RectTransform rect, float x, float y, float width, float height) =>
            SetRect(rect, Vector2.up, Vector2.up, new Vector2(x, -y - height), new Vector2(x + width, -y));

        private static void SetRect(RectTransform rect, Vector2 anchorMin, Vector2 anchorMax, Vector2 min, Vector2 max)
        {
            rect.anchorMin = anchorMin;
            rect.anchorMax = anchorMax;
            rect.offsetMin = min;
            rect.offsetMax = max;
        }

        private static Image Paint(RectTransform rect, Color color)
        {
            var image = rect.gameObject.AddComponent<Image>();
            image.color = color;
            image.raycastTarget = false;
            return image;
        }

        private static Image Block(Transform parent, string name, Color color, float x, float y, float width, float height)
        {
            RectTransform rect = NewRect(name, parent);
            Place(rect, x, y, width, height);
            return Paint(rect, color);
        }

        private static void HorizontalRule(Transform parent, string name, float y)
        {
            RectTransform rect = NewRect(name, parent);
            SetRect(rect, Vector2.up, Vector2.one, new Vector2(0f, -y - 1f), new Vector2(0f, -y));
            Paint(rect, Rule);
        }

        private Text Label(Transform parent, string value, int size, Color color, float x, float y, float width, float height,
            TextAnchor alignment = TextAnchor.MiddleLeft)
        {
            RectTransform rect = NewRect(value.Length > 0 ? value : "Readout", parent);
            Place(rect, x, y, width, height);
            Text label = rect.gameObject.AddComponent<Text>();
            label.font = font;
            label.fontSize = size;
            label.color = color;
            label.text = value;
            label.alignment = alignment;
            label.supportRichText = false;
            label.raycastTarget = false;
            return label;
        }

        private Text WorldLabel(string value, Color color, int size, float width)
        {
            Text label = Label(canvasRect, value, size, color, 0, 0, width, 28, TextAnchor.MiddleCenter);
            RectTransform rect = label.rectTransform;
            rect.anchorMin = rect.anchorMax = new Vector2(.5f, .5f);
            rect.sizeDelta = new Vector2(width, 28f);
            label.fontStyle = FontStyle.Bold;
            var outline = label.gameObject.AddComponent<Outline>();
            outline.effectColor = Page;
            outline.effectDistance = new Vector2(1.4f, -1.4f);
            return label;
        }

        private Button ActionButton(Transform parent, string caption, Action action, float x, float y, float width, float height)
        {
            RectTransform rect = NewRect(caption, parent);
            Place(rect, x, y, width, height);
            Image image = Paint(rect, Color.white);
            image.raycastTarget = true;
            Button button = rect.gameObject.AddComponent<Button>();
            button.targetGraphic = image;
            button.onClick.AddListener(() => action());
            if (!string.IsNullOrEmpty(caption))
            {
                Text label = Label(rect, caption, 15, TextMain, 0, 0, width, height, TextAnchor.MiddleCenter);
                SetRect(label.rectTransform, Vector2.zero, Vector2.one, new Vector2(4f, 0f), new Vector2(-4f, 0f));
            }
            TintButton(button, Control);
            return button;
        }

        private static void SetButtonState(Button button, bool active)
        {
            TintButton(button, active ? Selection : Control);
            button.GetComponentInChildren<Text>().color = active ? Accent : TextMain;
        }

        private static void TintButton(Button button, Color color)
        {
            ColorBlock colors = button.colors;
            colors.normalColor = color;
            colors.highlightedColor = Color.Lerp(color, TextMain, .15f);
            colors.selectedColor = Color.Lerp(color, Accent, .25f);
            colors.pressedColor = Color.Lerp(color, Accent, .30f);
            colors.disabledColor = Panel;
            button.colors = colors;
        }

        private IEnumerator Probe()
        {
            yield return null;
            if (data == null)
            {
                Application.Quit(1);
                yield break;
            }
            try
            {
                CheckProbe();
            }
            catch (Exception ex)
            {
                Debug.LogError($"[SkeletonReplay] PROBE FAILED: {ex}");
                Application.Quit(1);
                yield break;
            }

            if (Array.IndexOf(Environment.GetCommandLineArgs(), ProbePlaybackOption) >= 0)
            {
                bool passed = false;
                yield return MeasurePlayback(result => passed = result);
                if (!passed)
                {
                    Debug.LogError("[SkeletonReplay] PROBE FAILED: normal playback did not reach 30 rendered frames per second.");
                    Application.Quit(1);
                    yield break;
                }
            }

            string metric = ValueAfter(Environment.GetCommandLineArgs(), ProbeCurveOption);
            if (!string.IsNullOrEmpty(metric))
            {
                try
                {
                    CheckCurveProbe(metric);
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[SkeletonReplay] PROBE FAILED: {ex.Message}");
                    Application.Quit(1);
                    yield break;
                }
            }

            string imagePath = ValueAfter(Environment.GetCommandLineArgs(), ProbeImageOption);
            if (!string.IsNullOrEmpty(imagePath))
            {
                yield return new WaitForEndOfFrame();
                Texture2D image = ScreenCapture.CaptureScreenshotAsTexture();
                try
                {
                    File.WriteAllBytes(imagePath, image.EncodeToPNG());
                    Debug.Log($"[SkeletonReplay] Captured probe image {imagePath}");
                }
                catch (Exception ex)
                {
                    Debug.LogError($"[SkeletonReplay] PROBE FAILED: {ex.Message}");
                    Application.Quit(1);
                    yield break;
                }
                finally
                {
                    Destroy(image);
                }
            }
            Debug.Log("[SkeletonReplay] PROBE PASSED: stable seek, source-frame step, event anchor, loop, axes, camera presets.");
            Application.Quit(0);
        }

        private void CheckCurveProbe(string metric)
        {
            int channel = metric switch { "height" => 1, "path" => 2, _ => 0 };
            int index = Array.FindIndex(data.events, entry => entry.form?.curve != null &&
                (channel switch { 1 => entry.form.curve.heights, 2 => entry.form.curve.deviations,
                    _ => entry.form.curve.angles })?.Length > 0);
            if (index < 0) throw new InvalidOperationException($"No observations for curve {metric}.");
            SelectEvent(index, true);
            DrawSample();
            UpdateCaptions();
            if (!curveButton.gameObject.activeSelf) throw new InvalidOperationException("Missing form curve action.");
            curveButton.onClick.Invoke();
            curveMetrics[channel].onClick.Invoke();
            Canvas.ForceUpdateCanvases();
            Vector2 plotCenter = RectTransformUtility.WorldToScreenPoint(null, curveArea.TransformPoint(curveArea.rect.center));
            var pointer = new PointerEventData(EventSystem.current) { position = plotCenter };
            SeekCurve(pointer);
            double expected = Math.Max(WindowStart, data.events[index].t - .5 * curveBefore);
            if (!curvePanel.gameObject.activeSelf || curveMetric != channel || Math.Abs(clock - expected) > .001)
                throw new InvalidOperationException("Curve click did not seek the related skeleton timestamp.");
            DrawSample();
            UpdateCaptions();
            Debug.Log($"[SkeletonReplay] CURVE PASSED: {metric}, target {data.events[index].target_id}, seek {Timecode(clock)}.");
        }

        private IEnumerator MeasurePlayback(Action<bool> completed)
        {
            int savedEvent = selectedEvent;
            double savedTime = clock;
            int transitions = 0;
            SelectWhole(false);
            Seek(Math.Max(wholeStart, savedTime - 1.0), pause: false);
            speedIndex = 0;
            playing = true;
            var endOfFrame = new WaitForEndOfFrame();
            double warmupEnd = Time.realtimeSinceStartupAsDouble + 1.0;
            while (Time.realtimeSinceStartupAsDouble < warmupEnd) yield return endOfFrame;
            int previousFrame = shownIndex;
            double begin = Time.realtimeSinceStartupAsDouble, last = begin;
            var intervals = new List<double>(480);
            while (last - begin < 6.0)
            {
                yield return endOfFrame;
                double now = Time.realtimeSinceStartupAsDouble;
                intervals.Add(now - last);
                last = now;
                if (shownIndex != previousFrame) transitions++;
                previousFrame = shownIndex;
            }
            intervals.Sort();
            double fps = intervals.Count / (last - begin);
            double p95 = intervals[(int)Math.Ceiling(intervals.Count * .95) - 1] * 1000.0;
            Debug.Log(FormattableString.Invariant(
                $"[SkeletonReplay] Playback 1x: {fps:0.00} fps, render interval p95 {p95:0.00} ms, {intervals.Count} frames, {transitions} source-frame transitions, {Screen.width}x{Screen.height}."));
            selectedEvent = savedEvent;
            Seek(savedTime, pause: true);
            DrawSample();
            UpdateCaptions();
            completed(fps >= 30.0 && transitions > 0);
        }

        private void CheckShoulderProbe()
        {
            Frame FrameWithShoulder(double t, int round, float x, string state = "measured", bool gapBefore = false) =>
                new Frame { t = t, round = round, status = "RUNNING", break_before = gapBefore,
                    arms = new Arms { left = new Arm { shoulder = new Joint { p = new[] { x, 0f, 1f }, state = state } } } };
            Frame[] fixture =
            {
                FrameWithShoulder(0.0, 1, 0f),
                FrameWithShoulder(.04, 1, 0f),
                FrameWithShoulder(.08, 1, .4f),
                FrameWithShoulder(.12, 1, .9f, "predicted"),
                FrameWithShoulder(.16, 1, 0f, "missing"),
                FrameWithShoulder(.30, 1, .4f, gapBefore: true),
                FrameWithShoulder(.34, 1, 0f),
                FrameWithShoulder(.38, 2, 0f, "missing"),
                FrameWithShoulder(.42, 2, .6f),
            };
            Point[,] test = BuildShoulderTrack(fixture, .12);
            float displacement = test[2, 0].Position.x;
            if (displacement <= 0f || displacement > ShoulderSpeedMPerSecond * .04f ||
                test[3, 0].State != Provenance.Held || test[4, 0].State != Provenance.Held ||
                test[5, 0].Position != test[2, 0].Position || test[6, 0].Position.x >= displacement ||
                test[7, 0].Valid || test[8, 0].Position.x != .6f || test[8, 1].Valid)
                throw new InvalidOperationException("Shoulder motion limit, gap continuity, or round reset.");

            int held = 0;
            float peak = 0f;
            for (int i = 0; i < data.frames.Length; ++i)
            {
                for (int side = 0; side < 2; ++side)
                {
                    Point current = shoulderTrack[i, side];
                    if (current.State == Provenance.Held) ++held;
                    if (i == 0 || data.frames[i - 1].round != data.frames[i].round) continue;
                    Point previous = shoulderTrack[i - 1, side];
                    if (!previous.Valid) continue;
                    float step = Vector3.Distance(previous.Position, current.Position);
                    double dt = Continuous(data.frames[i - 1], data.frames[i])
                        ? data.frames[i].t - data.frames[i - 1].t : 0.0;
                    if (!current.Valid || step > ShoulderSpeedMPerSecond * dt + .00001)
                        throw new InvalidOperationException("Shoulder track broke continuity or exceeded speed limit.");
                    if (dt > 0.0) peak = Mathf.Max(peak, (float)(step / dt));
                }
            }
            Debug.Log($"[SkeletonReplay] SHOULDER PASSED: {held} held samples, peak {peak:0.000} m/s.");
        }

        private void CheckElbowProbe()
        {
            Point Measured(Vector3 position) => new Point(position, Provenance.Measured);
            var bend = new ElbowBend();
            Point shoulder = Measured(Vector3.zero), wrist = Measured(Vector3.forward * .40f);
            Point low = Measured(new Vector3(0f, -.12f, .20f));
            Point high = Measured(new Vector3(0f, .12f, .20f));
            Point first = StabilizeElbow(shoulder, wrist, low, .04f, ref bend);
            Vector3 originalPole = bend.Pole;
            Point inferred = StabilizeElbow(shoulder, wrist, new Point(high.Position, Provenance.Predicted),
                .04f, ref bend);
            if (inferred.Position != first.Position || inferred.State != Provenance.Predicted)
                throw new InvalidOperationException("An inferred elbow flipped the existing bend plane.");
            StabilizeElbow(shoulder, wrist, high, .04f, ref bend);
            float angle = Vector3.Angle(originalPole, bend.Pole);
            if (angle < .1f || angle > ElbowTurnDegPerSecond * .04f + .01f)
                throw new InvalidOperationException("Measured elbow reversal exceeded the angular rate limit.");
            Vector3 turn = bend.Pole;
            Point straight = Measured(new Vector3(0f, .006f, .20f));
            StabilizeElbow(shoulder, wrist, straight, .04f, ref bend);
            if (Vector3.Angle(turn, bend.Pole) > .05f || bend.Radius >= .12f)
                throw new InvalidOperationException("Near-extension should retain bend direction while reducing flex.");
            Point recovered = StabilizeElbow(shoulder, Measured(Vector3.forward * .49f), default, .04f, ref bend);
            if (!recovered.Valid || recovered.State != Provenance.Held || recovered.Position.z < .24f)
                throw new InvalidOperationException("Missing elbow should follow the moving endpoints in the held plane.");

            float Peak(bool stable, out int flips)
            {
                float peak = 0f;
                flips = 0;
                for (int side = 0; side < 2; ++side)
                {
                    Vector3 previousAxis = default, previousPole = default;
                    bool previousValid = false;
                    for (int i = 0; i < data.frames.Length; ++i)
                    {
                        Arm arm = GetArm(data.frames[i].arms, side);
                        Point s = shoulderTrack[i, side], w = ReadPoint(arm?.wrist);
                        Point e = stable ? elbowTrack[i, side] : ReadPoint(arm?.elbow);
                        Vector3 span = w.Position - s.Position;
                        bool valid = s.Valid && w.Valid && e.Valid && span.magnitude >= MinimumElbowSpanM;
                        Vector3 axis = span.normalized;
                        Vector3 pole = Vector3.ProjectOnPlane(e.Position - s.Position, axis);
                        valid &= pole.magnitude >= MinimumBendDirectionM;
                        if (valid && previousValid && Continuous(data.frames[i - 1], data.frames[i]))
                        {
                            float delta = Vector3.Angle(TransportElbowPole(axis, previousAxis, previousPole), pole);
                            peak = Mathf.Max(peak, delta);
                            if (delta > 40f) ++flips;
                            if (stable && delta > ElbowTurnDegPerSecond * (data.frames[i].t - data.frames[i - 1].t) + .10)
                                throw new InvalidOperationException("Replay elbow track exceeded its measured turn limit.");
                        }
                        previousValid = valid;
                        previousAxis = axis;
                        previousPole = pole.normalized;
                    }
                }
                return peak;
            }

            float originalPeak = Peak(false, out int originalFlips);
            float limitedPeak = Peak(true, out int limitedFlips);
            Debug.Log($"[SkeletonReplay] ELBOW PASSED: {originalFlips}->{limitedFlips} turns over 40 deg, peak {originalPeak:0.0}->{limitedPeak:0.0} deg/frame.");
        }

        private void CheckProbe()
        {
            void Require(bool condition, string description)
            {
                if (!condition) throw new InvalidOperationException(description);
            }

            Require(ToWorld(new[] { .1f, .2f, .3f }) == new Vector3(.1f, -.2f, .3f), "Camera axes");
            CheckShoulderProbe();
            CheckElbowProbe();
            playing = false;
            int referenceFrame = Mathf.Clamp(FrameAt(wholeStart), 0, Math.Max(0, data.frames.Length - 2));
            exactFrame = referenceFrame;
            clock = data.frames[referenceFrame].t;
            DrawSample();
            Pose prior = sampled[0];
            Step(1);
            int expected = Math.Min(data.frames.Length - 1, referenceFrame + 1);
            Require(exactFrame == expected && clock == data.frames[expected].t, "Forward source-frame step");
            Step(-1);
            Require(exactFrame == Math.Max(0, expected - 1), "Backward source-frame step");
            DrawSample();
            Require(shownIndex == referenceFrame && prior.Shoulder.Valid == sampled[0].Shoulder.Valid &&
                prior.Shoulder.Position == sampled[0].Shoulder.Position, "Stable repeated seek");

            int referenceEvent = selectedEvent >= 0 ? selectedEvent : data.events.Length > 0 ? 0 : -1;
            if (referenceEvent >= 0)
            {
                SelectEvent(referenceEvent, true);
                DrawSample();
                Require(clock == data.events[referenceEvent].t && displayedEvent == referenceEvent,
                    "Exact recorded event position on timeline");
            }
            double start = WindowStart, end = WindowEnd;
            if (end - start > .04)
            {
                double step = .005, overshoot = .013;
                for (int i = 0; i < 20; ++i)
                {
                    Seek(end - step, pause: true);
                    Advance(step + overshoot);
                    Require(Math.Abs(clock - (start + overshoot)) < 1e-7, "Loop wraps to original clip boundaries");
                }
            }

            float[] seekTimes = new float[150];
            var timer = new System.Diagnostics.Stopwatch();
            for (int i = 0; i < seekTimes.Length; ++i)
            {
                timer.Restart();
                Seek(data.frames[(i * 157) % data.frames.Length].t, pause: true);
                DrawSample();
                timer.Stop();
                seekTimes[i] = (float)timer.Elapsed.TotalMilliseconds;
            }
            Array.Sort(seekTimes);
            Debug.Log($"[SkeletonReplay] Seek+scene update p95 {seekTimes[142]:0.00} ms over {seekTimes.Length} seeks.");

            Preset(1);
            Require(Vector3.Dot(viewCamera.transform.forward, Vector3.forward) > .999f, "Front preset");
            Preset(2);
            Require(Vector3.Dot(viewCamera.transform.forward, Vector3.left) > .999f, "Side preset");
            Preset(3);
            Require(Vector3.Dot(viewCamera.transform.forward, Vector3.down) > .999f, "Top preset");
            Preset(0);
            Require(Mathf.Abs(Vector3.Dot(viewCamera.transform.forward, Vector3.down) - .5f) < .001f, "Oblique preset");
            if (referenceEvent >= 0) SelectEvent(referenceEvent, true);
            else Seek(data.frames[referenceFrame].t, pause: true);
            DrawSample();
            UpdateCaptions();
        }

        private void OnDestroy()
        {
            SceneManager.sceneLoaded -= EnterReplay;
            foreach (Material material in materials) Destroy(material);
        }
    }

    internal sealed class StrikeCurveGraphic : MaskableGraphic
    {
        private SkeletonReplayView.CurvePoint[] samples;
        private float duration, minimum, maximum;

        internal void SetCurve(SkeletonReplayView.CurvePoint[] points, float before, float lower, float upper, Color stroke)
        {
            samples = points;
            duration = before;
            minimum = lower;
            maximum = upper;
            color = stroke;
            SetVerticesDirty();
        }

        protected override void OnPopulateMesh(VertexHelper vertices)
        {
            vertices.Clear();
            if (samples == null || samples.Length == 0) return;
            Rect area = rectTransform.rect;
            Vector2? previous = null;
            foreach (var sample in samples)
            {
                var point = new Vector2(area.xMin + (1f - sample.before_s / duration) * area.width,
                    area.yMin + Mathf.InverseLerp(minimum, maximum, sample.value) * area.height);
                if (previous.HasValue && sample.connected)
                {
                    Vector2 start = previous.Value;
                    Vector2 direction = (point - start).normalized;
                    var width = new Vector2(-direction.y, direction.x);
                    AddQuad(vertices, start - width, start + width, point + width, point - width);
                }
                var corner = new Vector2(2.5f, 2.5f);
                var opposite = new Vector2(corner.x, -corner.y);
                AddQuad(vertices, point - corner, point - opposite, point + corner, point + opposite);
                previous = point;
            }
        }

        private void AddQuad(VertexHelper vertices, Vector2 a, Vector2 b, Vector2 c, Vector2 d)
        {
            int first = vertices.currentVertCount;
            vertices.AddVert(a, color, Vector2.zero);
            vertices.AddVert(b, color, Vector2.zero);
            vertices.AddVert(c, color, Vector2.zero);
            vertices.AddVert(d, color, Vector2.zero);
            vertices.AddTriangle(first, first + 1, first + 2);
            vertices.AddTriangle(first, first + 2, first + 3);
        }
    }
}
