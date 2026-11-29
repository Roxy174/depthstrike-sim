using System.Collections.Generic;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Converts one wire snapshot into the typed data the renderer uses:
    /// a PoseFrame in hero-local space, a game-status snapshot, projectiles and
    /// deduplicated gameplay events.
    ///
    /// Joints absent from a frame keep their last valid position. That is
    /// deliberate: MediaPipe can drop an arm for a frame or two, and snapping
    /// the bone back to the origin looks much worse than holding the last pose.
    /// </summary>
    public sealed class SnapshotPoseAdapter
    {
        private readonly PoseFrame frame = new PoseFrame();

        // Keep cached points in world space so moving the hero does not move an occluded wrist.
        private readonly Dictionary<string, Vector3> lastValidWorld = new Dictionary<string, Vector3>();
        private Transform stationRoot;
        private Vector3 stationOrigin;

        public Vector3 BodyOffsetWorld { get; private set; }

        // Event IDs already delivered; prevents UDP duplicates and replay loops
        // from firing the same hit twice.
        private readonly HashSet<int> seenEventIds = new HashSet<int>();

        // Events discovered since the last DrainEvents call.
        private readonly List<SnapshotEvent> pendingEvents = new List<SnapshotEvent>();

        // Latest projectiles, converted to world space for P4.
        private readonly List<ProjectileSnapshot> projectiles = new List<ProjectileSnapshot>();

        /// <summary>Current pose frame in hero-local space.</summary>
        public PoseFrame Frame => frame;

        /// <summary>True once at least one valid joint has been seen.</summary>
        public bool HasFrame { get; private set; }

        /// <summary>Evidence label passed through from Python (synthetic/recorded).</summary>
        public string Evidence { get; private set; } = "";

        /// <summary>Why the last Apply call failed, or null on success.</summary>
        public string LastError { get; private set; }

        /// <summary>Authoritative counters from the latest snapshot.</summary>
        public GameStatusSnapshot Game { get; } = new GameStatusSnapshot();

        public InterceptGuidanceDto Intercept { get; private set; }
        public float LastSnapshotAt { get; private set; } = float.NegativeInfinity;
        public double SampleTimeS { get; private set; }
        public int SampleSequence { get; private set; } = -1;

        /// <summary>Latest projectiles converted to world space.</summary>
        public IReadOnlyList<ProjectileSnapshot> Projectiles => projectiles;

        /// <summary>
        /// Validates and applies one snapshot. Returns false (and leaves the
        /// previous pose intact) when the schema does not match.
        /// </summary>
        public bool Apply(PoseSnapshotDto snapshot, Transform poseCamera, Transform heroRoot)
        {
            LastError = null;

            if (poseCamera == null || heroRoot == null)
            {
                LastError = "pose camera or hero root is missing";
                return false;
            }

            if (!SnapshotProtocol.TryValidate(snapshot, out string validationError))
            {
                LastError = validationError;
                return false;
            }

            Evidence = snapshot.evidence;
            Intercept = snapshot.intercept;
            LastSnapshotAt = Time.unscaledTime;
            SampleTimeS = snapshot.timestamp_s;
            SampleSequence = snapshot.frame_id;
            ApplyBodyTranslation(snapshot.intercept?.body_offset_m, poseCamera, heroRoot);

            // Game counters are authoritative; copy, never compute.
            if (snapshot.game != null)
            {
                Game.State = snapshot.game.state ?? Game.State;
                Game.Hearts = snapshot.game.hearts;
                Game.Score = snapshot.game.score;
                Game.Combo = snapshot.game.combo;
                Game.RemainingSeconds = snapshot.game.remaining_s;
            }

            // Convert every supplied joint and remember it for gap filling.
            if (snapshot.joints != null)
            {
                foreach (JointDto joint in snapshot.joints)
                {
                    if (joint == null || string.IsNullOrEmpty(joint.name)) continue;
                    if (!SnapshotProtocol.IsVector3(joint.position)) continue;

                    lastValidWorld[joint.name] = SnapshotProtocol.ToWorld(joint.position, poseCamera);
                }
            }

            ApplyJointsToFrame(heroRoot);

            // Player existence only needs one usable joint ever.
            HasFrame = lastValidWorld.Count > 0;

            ApplyEvents(snapshot, poseCamera);
            ApplyProjectiles(snapshot, poseCamera);

            return true;
        }

        private void ApplyBodyTranslation(float[] offset, Transform poseCamera, Transform heroRoot)
        {
            if (stationRoot != heroRoot)
            {
                stationRoot = heroRoot;
                stationOrigin = heroRoot.position;
                BodyOffsetWorld = Vector3.zero;
                lastValidWorld.Clear();
            }

            if (offset == null && BodyOffsetWorld == Vector3.zero) return;
            Vector3 worldOffset = Vector3.zero;
            if (offset != null)
            {
                if (!SnapshotProtocol.IsVector3(offset) || !(Mathf.Abs(offset[0]) <= .5f && Mathf.Abs(offset[2]) <= .3f))
                    return;
                worldOffset = poseCamera.TransformVector(new Vector3(offset[0], 0f, offset[2]));
            }
            BodyOffsetWorld = worldOffset;
            heroRoot.position = stationOrigin + worldOffset;
        }

        /// <summary>
        /// Copies the last-known wire joints into PoseFrame, synthesising the
        /// joints MediaPipe does not track (neck, spine, chest, hips) from the
        /// shoulders and hips.
        /// </summary>
        private void ApplyJointsToFrame(Transform heroRoot)
        {
            Vector3 leftShoulder, rightShoulder, leftHip, rightHip, nose;

            bool hasLeftShoulder = TryGetLocalJoint("left_shoulder", heroRoot, out leftShoulder);
            bool hasRightShoulder = TryGetLocalJoint("right_shoulder", heroRoot, out rightShoulder);
            bool hasLeftHip = TryGetLocalJoint("left_hip", heroRoot, out leftHip);
            bool hasRightHip = TryGetLocalJoint("right_hip", heroRoot, out rightHip);
            bool hasNose = TryGetLocalJoint("nose", heroRoot, out nose);

            // Arms: shoulder/elbow/wrist are the only joints the driver needs.
            if (hasLeftShoulder) frame[PoseJoint.LeftShoulder] = leftShoulder;
            if (hasRightShoulder) frame[PoseJoint.RightShoulder] = rightShoulder;
            SetIfKnown(PoseJoint.LeftElbow, "left_elbow", heroRoot);
            SetIfKnown(PoseJoint.RightElbow, "right_elbow", heroRoot);
            SetIfKnown(PoseJoint.LeftWrist, "left_wrist", heroRoot);
            SetIfKnown(PoseJoint.RightWrist, "right_wrist", heroRoot);

            // Hand tips: MediaPipe exposes index/pinky/thumb. Use the index tip
            // as the knuckle proxy, falling back to the wrist.
            SetIfKnown(PoseJoint.LeftHand, "left_index", heroRoot);
            SetIfKnown(PoseJoint.RightHand, "right_index", heroRoot);
            if (!lastValidWorld.ContainsKey("left_index") && lastValidWorld.ContainsKey("left_wrist"))
            {
                frame[PoseJoint.LeftHand] = frame[PoseJoint.LeftWrist];
            }
            if (!lastValidWorld.ContainsKey("right_index") && lastValidWorld.ContainsKey("right_wrist"))
            {
                frame[PoseJoint.RightHand] = frame[PoseJoint.RightWrist];
            }

            // Hips: the wire format has left/right only.
            bool hasHipMid = false;
            Vector3 hipMid = Vector3.zero;
            if (hasLeftHip && hasRightHip)
            {
                hipMid = (leftHip + rightHip) * 0.5f;
                hasHipMid = true;
            }
            else if (hasLeftHip)
            {
                hipMid = leftHip;
                hasHipMid = true;
            }
            else if (hasRightHip)
            {
                hipMid = rightHip;
                hasHipMid = true;
            }
            if (hasHipMid) frame[PoseJoint.Hips] = hipMid;

            // Shoulder midpoint drives the synthesised torso/neck.
            bool hasShoulderMid = false;
            Vector3 shoulderMid = Vector3.zero;
            if (hasLeftShoulder && hasRightShoulder)
            {
                shoulderMid = (leftShoulder + rightShoulder) * 0.5f;
                hasShoulderMid = true;
            }

            if (hasShoulderMid && hasHipMid)
            {
                // MediaPipe has no spine joints; place them along the hip-to-
                // shoulder line so the torso has a plausible orientation.
                frame[PoseJoint.Spine] = Vector3.Lerp(hipMid, shoulderMid, 0.5f);
                frame[PoseJoint.Chest] = Vector3.Lerp(hipMid, shoulderMid, 0.8f);
            }

            if (hasShoulderMid)
            {
                // Neck sits just above the shoulder midpoint; the nose is then
                // used as the head target, which turns the pig head naturally.
                frame[PoseJoint.Neck] = shoulderMid + Vector3.up * 0.10f;
            }

            if (hasNose)
            {
                frame[PoseJoint.Head] = nose;
            }
            else if (hasShoulderMid)
            {
                // Fallback when the face is not visible: keep the head upright.
                frame[PoseJoint.Head] = shoulderMid + Vector3.up * 0.35f;
            }

            // Legs intentionally untouched: no knee/ankle data in the stream,
            // and the current driver does not aim them.
        }

        /// <summary>Copies one known wire joint into the frame by name.</summary>
        private void SetIfKnown(PoseJoint target, string wireName, Transform heroRoot)
        {
            if (TryGetLocalJoint(wireName, heroRoot, out Vector3 value))
            {
                frame[target] = value;
            }
        }

        private bool TryGetLocalJoint(string wireName, Transform heroRoot, out Vector3 position)
        {
            if (!lastValidWorld.TryGetValue(wireName, out position)) return false;
            position = heroRoot.InverseTransformPoint(position);
            return true;
        }

        /// <summary>
        /// Converts and deduplicates gameplay events. The same event ID is only
        /// delivered once, no matter how many snapshots repeat it.
        /// </summary>
        private void ApplyEvents(PoseSnapshotDto snapshot, Transform poseCamera)
        {
            if (snapshot.events == null) return;

            for (int i = 0; i < snapshot.events.Length; i++)
            {
                SnapshotEventDto dto = snapshot.events[i];
                if (dto == null || string.IsNullOrEmpty(dto.type)) continue;

                // Python should send unique IDs; the frame-based fallback keeps
                // older exporters working without duplicating every frame.
                int eventId = dto.id != 0 ? dto.id : snapshot.frame_id * 1000 + i;
                if (!seenEventIds.Add(eventId)) continue;

                SnapshotEvent evt = new SnapshotEvent
                {
                    Id = eventId,
                    Type = dto.type,
                    Hand = dto.hand,
                    TargetId = dto.target_id,
                    Points = dto.points,
                    Timestamp = (float)snapshot.timestamp_s,
                    WorldPosition = SnapshotProtocol.IsVector3(dto.position)
                        ? SnapshotProtocol.ToWorld(dto.position, poseCamera)
                        : Vector3.zero
                };
                pendingEvents.Add(evt);
            }
        }

        /// <summary>Converts projectile positions to world space for P4.</summary>
        private void ApplyProjectiles(PoseSnapshotDto snapshot, Transform poseCamera)
        {
            projectiles.Clear();
            if (snapshot.projectiles == null) return;

            foreach (ProjectileDto dto in snapshot.projectiles)
            {
                if (dto == null || !SnapshotProtocol.IsVector3(dto.position)) continue;

                projectiles.Add(new ProjectileSnapshot
                {
                    Id = dto.id,
                    Kind = dto.kind,
                    WorldPosition = SnapshotProtocol.ToWorld(dto.position, poseCamera),
                    // Rotation stays identity until P4 defines the bird spin
                    // convention; position is enough for interpolation.
                    WorldRotation = Quaternion.identity,
                    Alive = dto.alive,
                    RadiusM = float.IsNaN(dto.radius_m) || float.IsInfinity(dto.radius_m) ? 0f : dto.radius_m
                });
            }
        }

        /// <summary>
        /// Returns and clears events discovered since the previous call. P4
        /// should call this once per frame after the pose has been applied.
        /// </summary>
        public List<SnapshotEvent> DrainEvents()
        {
            List<SnapshotEvent> drained = new List<SnapshotEvent>(pendingEvents);
            pendingEvents.Clear();
            return drained;
        }

        /// <summary>
        /// Forgets delivered event IDs. Used when a JSONL replay loops so the
        /// recorded hits can play again on the next pass.
        /// </summary>
        public void ResetEventHistory()
        {
            seenEventIds.Clear();
        }
    }
}
