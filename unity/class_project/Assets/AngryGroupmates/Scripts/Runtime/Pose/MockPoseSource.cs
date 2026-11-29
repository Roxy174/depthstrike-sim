using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Temporary preview source for P2. It produces a boxing guard with
    /// alternating jabs directly in the character's local space, so the skeleton
    /// driver can be validated before the Python pose stream exists.
    /// All positions are meters in the hero prefab's local space (+Z forward).
    /// </summary>
    public sealed class MockPoseSource : MonoBehaviour, IPoseSource
    {
        [Tooltip("Playback speed multiplier for the jab cycle.")]
        public float speed = 1f;

        // One reusable frame; the driver reads it immediately in LateUpdate.
        private readonly PoseFrame frame = new PoseFrame();

        /// <inheritdoc />
        public bool TryGetPose(out PoseFrame result)
        {
            BuildFrame(Time.time);
            result = frame;
            return true;
        }

        /// <summary>
        /// Builds a guard pose and blends one arm at a time toward an extended
        /// jab. The two arms are phase-shifted by half a cycle, so the preview
        /// never shows a symmetric T-pose.
        /// </summary>
        private void BuildFrame(float time)
        {
            float t = time * speed;

            // Unclamped sine gives a natural wind-up; clamping the doubled value
            // holds the fist at full extension for a beat before retracting.
            float leftPunch = Mathf.Clamp01(Mathf.Sin(t * 2.1f) * 2f);
            float rightPunch = Mathf.Clamp01(Mathf.Sin(t * 2.1f + Mathf.PI) * 2f);

            // Small vertical bob keeps the character from looking frozen.
            float bob = Mathf.Sin(t * 4.2f) * 0.01f;

            // ---------- Torso and head ----------
            // The driver currently only uses the neck/head direction; these
            // values keep the head upright while the body bobs slightly.
            frame[PoseJoint.Hips] = new Vector3(0f, 0.95f, 0f);
            frame[PoseJoint.Spine] = new Vector3(0f, 1.15f + bob, 0f);
            frame[PoseJoint.Chest] = new Vector3(0f, 1.35f + bob, 0f);
            frame[PoseJoint.Neck] = new Vector3(0f, 1.48f + bob, 0f);
            frame[PoseJoint.Head] = new Vector3(0f, 1.65f + bob, 0f);

            // ---------- Shoulders ----------
            // Left is -X when the character faces +Z (Unity's right-handed view
            // of the character's own left side).
            frame[PoseJoint.LeftShoulder] = new Vector3(-0.17f, 1.43f + bob, 0f);
            frame[PoseJoint.RightShoulder] = new Vector3(0.17f, 1.43f + bob, 0f);

            // ---------- Left arm ----------
            // Guard: elbow down and slightly forward, fist up in front of the
            // cheek. Jab: elbow lifts, wrist drives forward along +Z.
            Vector3 leftElbowGuard = new Vector3(-0.34f, 1.20f, 0.16f);
            Vector3 leftElbowJab = new Vector3(-0.26f, 1.38f, 0.34f);
            Vector3 leftWristGuard = new Vector3(-0.18f, 1.42f, 0.42f);
            Vector3 leftWristJab = new Vector3(-0.10f, 1.45f, 0.72f);

            Vector3 leftElbow = Vector3.Lerp(leftElbowGuard, leftElbowJab, leftPunch);
            Vector3 leftWrist = Vector3.Lerp(leftWristGuard, leftWristJab, leftPunch);
            frame[PoseJoint.LeftElbow] = leftElbow;
            frame[PoseJoint.LeftWrist] = leftWrist;
            // Hand tip continues the forearm; kept for the P3 hand aiming pass.
            frame[PoseJoint.LeftHand] = leftWrist + new Vector3(0f, 0.02f, 0.07f);

            // ---------- Right arm ----------
            // Mirrored on X; the phase shift makes it punch while the left
            // retracts.
            Vector3 rightElbowGuard = new Vector3(0.34f, 1.20f, 0.16f);
            Vector3 rightElbowJab = new Vector3(0.26f, 1.38f, 0.34f);
            Vector3 rightWristGuard = new Vector3(0.18f, 1.42f, 0.42f);
            Vector3 rightWristJab = new Vector3(0.10f, 1.45f, 0.72f);

            Vector3 rightElbow = Vector3.Lerp(rightElbowGuard, rightElbowJab, rightPunch);
            Vector3 rightWrist = Vector3.Lerp(rightWristGuard, rightWristJab, rightPunch);
            frame[PoseJoint.RightElbow] = rightElbow;
            frame[PoseJoint.RightWrist] = rightWrist;
            frame[PoseJoint.RightHand] = rightWrist + new Vector3(0f, 0.02f, 0.07f);

            // ---------- Legs ----------
            // Static for P2; the full-body pass will drive these from the
            // Python leg landmarks.
            frame[PoseJoint.LeftHip] = new Vector3(-0.10f, 0.90f, 0f);
            frame[PoseJoint.LeftKnee] = new Vector3(-0.12f, 0.50f, 0.02f);
            frame[PoseJoint.LeftAnkle] = new Vector3(-0.12f, 0.08f, 0f);
            frame[PoseJoint.RightHip] = new Vector3(0.10f, 0.90f, 0f);
            frame[PoseJoint.RightKnee] = new Vector3(0.12f, 0.50f, 0.02f);
            frame[PoseJoint.RightAnkle] = new Vector3(0.12f, 0.08f, 0f);
        }
    }
}
