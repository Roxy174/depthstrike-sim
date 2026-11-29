using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Stable joint indices for one pose frame. The numeric values are part of
    /// the Python -> Unity contract, so never reorder existing entries; add new
    /// joints at the end only.
    /// </summary>
    public enum PoseJoint
    {
        Hips = 0,
        Spine = 1,
        Chest = 2,
        Neck = 3,
        Head = 4,
        LeftShoulder = 5,
        LeftElbow = 6,
        LeftWrist = 7,
        LeftHand = 8,
        RightShoulder = 9,
        RightElbow = 10,
        RightWrist = 11,
        RightHand = 12,
        LeftHip = 13,
        LeftKnee = 14,
        LeftAnkle = 15,
        RightHip = 16,
        RightKnee = 17,
        RightAnkle = 18,

        // Sentinel used for array sizing; never a real joint.
        Count = 19
    }

    /// <summary>
    /// One frame of tracked joints in the character's local space:
    /// +X is the character's right, +Y is up, +Z is forward, units are meters.
    /// The pose driver only consumes directions, so the origin may be the feet
    /// or the hip without changing the result.
    /// </summary>
    public sealed class PoseFrame
    {
        // Fixed-size storage keeps the frame allocation-free at runtime and
        // makes the joint order explicit instead of relying on a dictionary.
        private readonly Vector3[] positions = new Vector3[(int)PoseJoint.Count];

        /// <summary>Reads or writes one joint position.</summary>
        public Vector3 this[PoseJoint joint]
        {
            get => positions[(int)joint];
            set => positions[(int)joint] = value;
        }

        /// <summary>Resets every joint to the origin.</summary>
        public void Clear()
        {
            System.Array.Clear(positions, 0, positions.Length);
        }
    }

    /// <summary>
    /// Anything that can supply the latest pose. P2 uses MockPoseSource; P3
    /// replaces it with the UDP snapshot receiver or the JSONL replay source.
    /// </summary>
    public interface IPoseSource
    {
        /// <summary>
        /// Returns true when a usable frame is available. The returned frame may
        /// be reused by the source on the next call, so read it immediately.
        /// </summary>
        bool TryGetPose(out PoseFrame frame);
    }
}
