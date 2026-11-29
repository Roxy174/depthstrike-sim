using System.Collections.Generic;
using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Contract shared by the UDP and JSONL sources. Presentation code (birds,
    /// feedback) only needs this interface, so it never has to know whether the
    /// data came from the network or a recording.
    /// </summary>
    public interface ISnapshotSource : IPoseSource
    {
        /// <summary>Pose, counters, projectiles and event history for the latest frame.</summary>
        SnapshotPoseAdapter Adapter { get; }

        /// <summary>Human-readable stream state ("live", "replaying 12/60", ...).</summary>
        string Status { get; }

        /// <summary>Removes and returns gameplay events not yet consumed.</summary>
        List<SnapshotEvent> DrainEvents();
    }

    /// <summary>
    /// A gameplay event that has passed schema validation and event-ID dedupe.
    /// P4 consumes these to spawn explosion/feather/score feedback; P3 only
    /// exposes them.
    /// </summary>
    public sealed class SnapshotEvent
    {
        public int Id;
        public string Type;
        public string Hand;
        public int TargetId;
        public int Points;
        public float Timestamp;
        public Vector3 WorldPosition;
    }

    /// <summary>
    /// Authoritative counters copied out of the wire DTO. Unity never increments
    /// these itself; Python owns the game rules.
    /// </summary>
    public sealed class GameStatusSnapshot
    {
        public string State = "idle";
        public int Hearts;
        public int Score;
        public int Combo;
        public float RemainingSeconds;
    }

    /// <summary>
    /// One bird or bomb converted into scene space. Rotation is reserved for P4;
    /// the adapter currently leaves it at identity.
    /// </summary>
    public sealed class ProjectileSnapshot
    {
        public int Id;
        public string Kind;
        public Vector3 WorldPosition;
        public Quaternion WorldRotation = Quaternion.identity;
        public bool Alive;
        public float RadiusM;
    }
}
