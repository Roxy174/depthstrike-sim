using UnityEngine;

namespace AngryGroupmates
{
    /// <summary>
    /// Drives the Mixamo humanoid bones from pose positions. The Animator on the
    /// hero prefab is disabled; this script is the only runtime writer of the
    /// arm and neck bone rotations.
    ///
    /// Each bone is aimed in world space by rotating it until the vector to its
    /// child matches the tracked joint direction. Parent bones are processed
    /// first so later aims use the already-updated child positions.
    /// </summary>
    public sealed class SkeletonPoseDriver : MonoBehaviour
    {
        [Tooltip("How quickly bones chase the target pose. Higher values are snappier; 0 snaps instantly.")]
        public float sharpness = 18f;

        // Bone cache, resolved once from the imported Mixamo hierarchy.
        private Transform neck;
        private Transform head;
        private Transform leftArm;
        private Transform leftForeArm;
        private Transform leftHand;
        private Transform rightArm;
        private Transform rightForeArm;
        private Transform rightHand;

        // Pose source is an interface so P3 can swap in the network/replay
        // source without touching this driver.
        private IPoseSource source;
        private const float ArmHoldSeconds = .15f;
        private const float ArmTurnDegreesPerSecond = 660f;

        private sealed class ArmPose
        {
            public Vector3 Upper;
            public Vector3 Lower;
            public float ObservedAt = float.NegativeInfinity;
            public Transform Fist;
        }

        private readonly ArmPose leftPose = new ArmPose();
        private readonly ArmPose rightPose = new ArmPose();

        /// <summary>Finds the source and caches the bones by their Mixamo names.</summary>
        private void Awake()
        {
            source = GetComponent<IPoseSource>();

            neck = FindBone("mixamorig:Neck");
            head = FindBone("mixamorig:Head");
            leftArm = FindBone("mixamorig:LeftArm");
            leftForeArm = FindBone("mixamorig:LeftForeArm");
            leftHand = FindBone("mixamorig:LeftHand");
            rightArm = FindBone("mixamorig:RightArm");
            rightForeArm = FindBone("mixamorig:RightForeArm");
            rightHand = FindBone("mixamorig:RightHand");
        }

        /// <summary>
        /// Applies the latest tracked pose after normal animation/update work so
        /// no other system overwrites the bones in the same frame.
        /// </summary>
        private void LateUpdate()
        {
            // A source may be added after Awake when the scene is assembled at
            // edit time; retry until one appears instead of giving up forever.
            if (source == null)
            {
                source = GetComponent<IPoseSource>();
                if (source == null) return;
            }

            // Poll even after a disconnect so a fresh packet can restore the stream.
            bool hasPose = source.TryGetPose(out PoseFrame frame);
            if (source is UdpSnapshotSource udp && udp.Adapter.Intercept != null)
            {
                InterceptGuidanceDto guide = udp.Status == "live" ? udp.Adapter.Intercept : null;
                DriveArm(udp, leftPose, leftArm, leftForeArm, leftHand, -1f,
                    guide?.left_shoulder_m, guide?.left_elbow_m, guide?.left_wrist_m);
                DriveArm(udp, rightPose, rightArm, rightForeArm, rightHand, 1f,
                    guide?.right_shoulder_m, guide?.right_elbow_m, guide?.right_wrist_m);
                if (guide != null && hasPose)
                    Aim(neck, head, transform.rotation * (frame[PoseJoint.Head] - frame[PoseJoint.Neck]));
            }
            else if (hasPose)
            {
                // Convert local pose directions to world space before aiming each chain.
                Quaternion rootRotation = transform.rotation;
                Aim(neck, head, rootRotation * (frame[PoseJoint.Head] - frame[PoseJoint.Neck]));
                Aim(leftArm, leftForeArm,
                    rootRotation * (frame[PoseJoint.LeftElbow] - frame[PoseJoint.LeftShoulder]));
                Aim(leftForeArm, leftHand,
                    rootRotation * (frame[PoseJoint.LeftWrist] - frame[PoseJoint.LeftElbow]));
                Aim(rightArm, rightForeArm,
                    rootRotation * (frame[PoseJoint.RightElbow] - frame[PoseJoint.RightShoulder]));
                Aim(rightForeArm, rightHand,
                    rootRotation * (frame[PoseJoint.RightWrist] - frame[PoseJoint.RightElbow]));
            }

            // Apply after the rig moves, including before the first pose arrives.
            PresentFist(leftPose, leftHand, -1f);
            PresentFist(rightPose, rightHand, 1f);
        }

        private void DriveArm(UdpSnapshotSource udp, ArmPose arm, Transform upper, Transform lower,
            Transform hand, float side, float[] shoulder, float[] elbow, float[] wrist)
        {
            if (SnapshotProtocol.IsVector3(shoulder) && SnapshotProtocol.IsVector3(elbow) &&
                SnapshotProtocol.IsVector3(wrist) && udp.poseCamera != null)
            {
                Vector3 upperDir = SnapshotProtocol.ToWorld(elbow, udp.poseCamera) -
                    SnapshotProtocol.ToWorld(shoulder, udp.poseCamera);
                Vector3 lowerDir = SnapshotProtocol.ToWorld(wrist, udp.poseCamera) -
                    SnapshotProtocol.ToWorld(elbow, udp.poseCamera);
                if (upperDir.sqrMagnitude > .0009f && upperDir.sqrMagnitude < .28f &&
                    lowerDir.sqrMagnitude > .0009f && lowerDir.sqrMagnitude < .25f)
                {
                    arm.Upper = upperDir;
                    arm.Lower = lowerDir;
                    arm.ObservedAt = Time.unscaledTime;
                }
            }

            bool recent = Time.unscaledTime - arm.ObservedAt <= ArmHoldSeconds;
            Aim(upper, lower, recent ? arm.Upper : transform.rotation * new Vector3(side * .22f, -.75f, .42f),
                ArmTurnDegreesPerSecond);
            Aim(lower, hand, recent ? arm.Lower : transform.rotation * new Vector3(-side * .08f, .52f, .70f),
                ArmTurnDegreesPerSecond);
        }

        private void PresentFist(ArmPose arm, Transform hand, float side)
        {
            if (hand == null) return;
            if (arm.Fist == null)
            {
                arm.Fist = hand.Find(side < 0f ? "GloveLeft/Closed Fist" : "GloveRight/Closed Fist");
                if (arm.Fist == null) return;
            }
            Quaternion rotation = InterceptCameraView.FixedFistRotation(transform.rotation, side);
            Vector3 wrist = arm.Fist.parent.position;
            arm.Fist.SetPositionAndRotation(
                wrist - rotation * Vector3.up * InterceptCameraView.AvatarFistInset, rotation);
        }

        /// <summary>
        /// Rotates <paramref name="bone"/> so the vector from it to
        /// <paramref name="child"/> points along <paramref name="targetDirection"/>.
        /// The rotation is smoothed to hide tracking jitter.
        /// </summary>
        private void Aim(Transform bone, Transform child, Vector3 targetDirection, float degreesPerSecond = 0f)
        {
            if (bone == null || child == null) return;

            Vector3 currentDirection = child.position - bone.position;
            if (currentDirection.sqrMagnitude < 1e-6f || targetDirection.sqrMagnitude < 1e-6f) return;

            // FromToRotation is a world-space delta; multiplying it on the left
            // preserves the bone's roll while correcting its aim.
            Quaternion delta = Quaternion.FromToRotation(currentDirection.normalized, targetDirection.normalized);
            Quaternion targetRotation = delta * bone.rotation;

            if (sharpness <= 0f)
            {
                bone.rotation = targetRotation;
                return;
            }

            // Follow pose packets at render cadence even during hit feedback.
            float blend = 1f - Mathf.Exp(-sharpness * Time.unscaledDeltaTime);
            Quaternion smoothed = Quaternion.Slerp(bone.rotation, targetRotation, blend);
            bone.rotation = degreesPerSecond > 0f ? Quaternion.RotateTowards(bone.rotation, smoothed,
                Mathf.Min(degreesPerSecond * Time.unscaledDeltaTime, 15f)) : smoothed;
        }

        /// <summary>Finds one Mixamo bone under the hero hierarchy.</summary>
        private Transform FindBone(string boneName)
        {
            foreach (Transform candidate in GetComponentsInChildren<Transform>(true))
            {
                if (candidate.name == boneName) return candidate;
            }

            Debug.LogError($"[AngryGroupmates] Pose driver could not find bone '{boneName}'.");
            return null;
        }
    }
}
