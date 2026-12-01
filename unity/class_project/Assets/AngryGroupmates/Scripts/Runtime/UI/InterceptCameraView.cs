using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;

namespace AngryGroupmates
{
    /// <summary>Presentation-only camera views for a streamed intercept round.</summary>
    public sealed class InterceptCameraView : MonoBehaviour
    {
        private const float HandHoldSeconds = .15f;
        private const float GuardSlideLimit = .11f;
        private const float ReacquireSpeed = 4.5f;
        private const float ReacquireSpeedLimit = 7.15f;
        private const float ReacquireResponseSeconds = .030f;
        private const float MaxObservedSpeed = 8f;
        private const float MaxLeadSeconds = .018f;
        private const float MaxLeadDistance = .045f;
        private const float UnsupportedReturnDistance = .24f;
        private const float ReturnAgreementDistance = .12f;
        private const float ReturnConfirmationSeconds = .13f;
        private const float GuardNearClipMargin = .06f;
        private const float FistHandoffSeconds = .10f;
        private const float MaxFistHandoffStep = .09f;
        private const float MeasuredFistHandoffError = .18f;
        private const float MeasuredFistCatchupSpeed = .9f;
        private const float VisibleFistSpeed = 7.2f;
        private const float VisibleFistStep = .085f;
        private const float VisibleElbowSpeed = 4.8f;
        private const float VisibleElbowStep = .065f;
        private const float ObservedElbowHoldSeconds = .16f;
        private const float ObservedElbowReturnSpeed = .9f;
        private const string FistResource = "DepthStrike/Fists/";
        private const string SleeveProfileResource = "DepthStrike/CompetitionGloves/arm_";
        // The asset starts at the wrist. The holder remains centred at the game contact point.
        internal const float FistToSleeveSeat = .05616f;
        internal const float AvatarFistInset = .0135f;
        private static readonly Quaternion LeftGuard = MakeBoxingGuard(-1f);
        private static readonly Quaternion RightGuard = MakeBoxingGuard(1f);

        private enum FistObservation { Missing, WithWrist, WithoutWrist }

        private sealed class GloveMotion
        {
            public bool Initialized;
            public Vector3 WorldPosition;
            public Vector3 WorldTarget;
            public float MeasuredAt = float.NegativeInfinity;
            public float SnapshotAt = float.NegativeInfinity;
            public double SampleTime = double.NaN;
            public int Sequence = -1;
            public int PendingSequence = -1;
            public float PendingAt;
            public Vector3 PendingPosition;
            public Vector3 Velocity;
            public bool CanLead;
            public bool Reacquiring = true;
            public float[] Shoulder;
            public float[] Elbow;
            public ContinuousSleeve Sleeve;
            public Vector3 ShoulderWorld;
            public Vector3 RenderShoulderWorld;
            public Vector3 RenderElbowWorld;
            public Vector3 ObservedElbowWorld;
            public Vector3 ObservedElbowShoulderOffset;
            public float ObservedElbowAt = float.NegativeInfinity;
            public float ObservedElbowAge;
            public bool RecoveringObservedElbow;
            public Vector3 SleeveEndpointShoulder;
            public Vector3 SleeveEndpointWrist;
            public Vector3 PredictedElbowWorld;
            public float PredictedElbowAt = float.NegativeInfinity;
            public string SleeveElbowSource = "reconstructed";
            public Vector3 SleeveBendOffset;
            public bool HasSleeveBend;
            public float SleeveRecoveryWeight;
            public Vector3 ElbowWorld;
            public Vector3 TrackedShoulder;
            public Vector3 TrackedElbow;
            public float ArmMeasuredAt = float.NegativeInfinity;
            public bool HasArm;
            public bool ArmMeasured;
            public bool ArmInView;
            public float WristDepthM = -1f;
            public ArmTrackingOverlay Overlay;
            public Renderer HandRenderer;
            public GameObject AvatarGlove;
            public Material[] SolidMaterials;
            public Material[] TraceMaterials;
            public string ReconstructionState;
            public bool BlendingReconstructedWrist;
            public Vector3 ReconstructedShoulder;
            public Vector3 ReconstructedElbow;
            public Vector3 ReconstructedVelocity;
            public bool CanLeadReconstructedWrist;
            public Vector2 ReconstructedLengths;
            public Vector3 ReconstructedBend;
            public float ReconstructedElbowWeight;
            public float RenderedElbowWeight;
            public Vector3 ElbowAnchorWorld;
            public Vector3 RenderedArmAxis;
            public Vector3 RenderedBend;
            public float ReachResidual = -1f;
            public float[] InteractionCenter;
            public Vector3 CenterOffset;
            public Vector3 LastAnatomicalOffset;
            public Vector3 VisibleFist;
            public Vector3 VisibleWrist;
            public bool HasVisibleFist;
            public bool FistStepLimited;
            public FistObservation FistObservation;
            public float FistHandoffRemaining;
        }

        private readonly GloveMotion leftMotion = new GloveMotion();
        private readonly GloveMotion rightMotion = new GloveMotion();
        private Camera sceneCamera;
        private UdpSnapshotSource source;
        private BattleFeedbackSystem feedback;
        private Transform foreground;
        private Transform leftGlove;
        private Transform rightGlove;
        private Material sleeveMaterial;
        private Material overlayMaterial;
        private Material traceGloveMaterial;
        private Renderer[] bodyRenderers;
        private bool[] originalRenderStates;
        private readonly HashSet<Renderer> replacedGloveRenderers = new HashSet<Renderer>();
        private readonly Dictionary<SkinnedMeshRenderer, (Mesh original, Mesh fitted)> handSkinMeshes =
            new Dictionary<SkinnedMeshRenderer, (Mesh, Mesh)>();
        private Vector3 thirdPosition;
        private Quaternion thirdRotation;
        private float thirdFov;
        private float thirdNearClip;
        private Vector3 firstPosition;
        private Quaternion firstRotation;
        private Quaternion trackedRotation;
        private Quaternion levelTrackingRotation;
        private Vector3 cameraBodyOffset;
        private bool hasTrackedEye;
        private Vector3 trackedEye;
        private Vector3 stationEye;
        private Vector3 candidateEye;
        private double candidateSince;
        private double lastStationSample = double.NegativeInfinity;
        private bool hasStation;
        private bool showTracking;
        private bool? lastIncomingMode;

        public bool Available => foreground != null;
        public bool FirstPerson { get; private set; }
        public static bool SwitchPressed => Keyboard.current?.vKey.wasPressedThisFrame == true;

        public void Initialize(Camera camera, UdpSnapshotSource poseSource, BattleFeedbackSystem battleFeedback)
        {
            sceneCamera = camera;
            source = poseSource;
            feedback = battleFeedback;
            Transform hero = source.heroRoot;
            if (hero == null || source.poseCamera == null) return;

            Vector3 direction = Vector3.ProjectOnPlane(source.poseCamera.position - hero.position, Vector3.up);
            if (direction.sqrMagnitude < 1e-6f) return;
            direction.Normalize();
            if (feedback != null) feedback.TrackingCameraActive = true;

            Vector3 cameraRight = Vector3.Cross(Vector3.up, direction);
            thirdPosition = camera.transform.position + direction * .60f + Vector3.up * .90f + cameraRight * .82f;
            Vector3 thirdAim = hero.position + direction * 1.65f + Vector3.up * 1.12f;
            thirdRotation = Quaternion.LookRotation(thirdAim - thirdPosition, Vector3.up);
            thirdFov = camera.fieldOfView;
            thirdNearClip = camera.nearClipPlane;
            firstPosition = hero.position + direction * .14f + Vector3.up * 1.61f;
            Vector3 aim = hero.position + direction * 2.3f + Vector3.up * 1.12f;
            firstRotation = Quaternion.LookRotation(aim - firstPosition, Vector3.up);
            trackedRotation = levelTrackingRotation = Quaternion.LookRotation(direction + Vector3.down * .3443f, Vector3.up);

            bodyRenderers = hero.GetComponentsInChildren<Renderer>(true);
            originalRenderStates = new bool[bodyRenderers.Length];
            for (int i = 0; i < bodyRenderers.Length; i++)
                originalRenderStates[i] = bodyRenderers[i].forceRenderingOff;

            foreground = new GameObject("First Person Fists").transform;
            traceGloveMaterial = CreateTraceGloveMaterial();
            leftGlove = CreateFist("Left", leftMotion);
            rightGlove = CreateFist("Right", rightMotion);
            Transform[] parts = hero.GetComponentsInChildren<Transform>(true);
            leftMotion.AvatarGlove = AttachAvatarGlove(parts, "GloveLeft", leftGlove);
            rightMotion.AvatarGlove = AttachAvatarGlove(parts, "GloveRight", rightGlove);
            ClearAvatarPalmGeometry();
            sleeveMaterial = new Material(Shader.Find("Universal Render Pipeline/Lit"));
            var avatarSleeve = Array.Find(bodyRenderers, renderer =>
                renderer is SkinnedMeshRenderer && renderer.name == "Beta_Surface");
            sleeveMaterial.color = avatarSleeve?.sharedMaterial != null
                ? avatarSleeve.sharedMaterial.color
                : new Color(.30f, .46f, .72f);
            sleeveMaterial.SetFloat("_Smoothness", .22f);
            leftMotion.Sleeve = CreateSleeve("left");
            rightMotion.Sleeve = CreateSleeve("right");
            overlayMaterial = new Material(Shader.Find("Universal Render Pipeline/Unlit"));
            leftMotion.Overlay = new ArmTrackingOverlay(foreground, overlayMaterial, new Color(.30f, .88f, 1f));
            rightMotion.Overlay = new ArmTrackingOverlay(foreground, overlayMaterial, new Color(1f, .68f, .27f));
            SetTrackingView(Array.IndexOf(Environment.GetCommandLineArgs(), "--depthstrike-tracking-arms") >= 0);
            SetFirstPerson(true);
        }

        private static Material CreateTraceGloveMaterial()
        {
            var material = new Material(Shader.Find("Universal Render Pipeline/Unlit"));
            material.SetColor("_BaseColor", new Color(1f, .75f, .24f, .30f));
            material.SetFloat("_Surface", 1f);
            material.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
            material.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
            material.SetFloat("_ZWrite", 0f);
            material.SetOverrideTag("RenderType", "Transparent");
            material.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            material.renderQueue = (int)RenderQueue.Transparent;
            return material;
        }

        private Transform CreateFist(string side, GloveMotion motion)
        {
            Transform wrist = new GameObject("Fist" + side).transform;
            wrist.SetParent(foreground, false);
            var asset = Resources.Load<GameObject>(FistResource + side.ToLowerInvariant());
            Transform model = Instantiate(asset, wrist, false).transform;
            model.localPosition = Vector3.down * FistToSleeveSeat;
            motion.HandRenderer = model.GetComponentInChildren<MeshRenderer>();
            motion.HandRenderer.shadowCastingMode = ShadowCastingMode.Off;
            motion.HandRenderer.receiveShadows = false;
            var shader = Shader.Find("Universal Render Pipeline/Lit");
            var skin = new Material(shader) { name = "Fist Skin" };
            skin.SetColor("_BaseColor", new Color(.82f, .54f, .45f));
            skin.SetFloat("_Smoothness", .24f);
            motion.SolidMaterials = new[] { skin };
            motion.TraceMaterials = new[] { traceGloveMaterial };
            motion.HandRenderer.sharedMaterials = motion.SolidMaterials;
            return wrist;
        }

        private GameObject AttachAvatarGlove(Transform[] parts, string socketName, Transform viewGlove)
        {
            Transform socket = Array.Find(parts, part => part.name == socketName);
            if (socket == null) return null;

            foreach (var renderer in socket.GetComponentsInChildren<Renderer>(true))
                replacedGloveRenderers.Add(renderer);
            GameObject model = Instantiate(viewGlove.GetChild(0).gameObject, socket, false);
            model.name = "Closed Fist";
            // The trimmed Mixamo sleeve ends just behind its wrist joint.
            model.transform.localPosition = Vector3.down * AvatarFistInset;
            var rendererOnRig = model.GetComponentInChildren<MeshRenderer>();
            rendererOnRig.shadowCastingMode = ShadowCastingMode.On;
            rendererOnRig.receiveShadows = true;

            return model;
        }

        private void ClearAvatarPalmGeometry()
        {
            Transform left = leftMotion.AvatarGlove?.transform.parent.parent;
            Transform right = rightMotion.AvatarGlove?.transform.parent.parent;
            if (left == null && right == null) return;
            foreach (Renderer renderer in bodyRenderers)
            {
                if (!(renderer is SkinnedMeshRenderer skin) || skin.sharedMesh == null || !skin.sharedMesh.isReadable)
                    continue;
                Mesh sourceMesh = skin.sharedMesh;
                Transform[] bones = skin.bones;
                var handBones = Array.ConvertAll(bones, bone => bone != null &&
                    ((left != null && (bone == left || bone.IsChildOf(left))) ||
                     (right != null && (bone == right || bone.IsChildOf(right)))));
                if (!Array.Exists(handBones, isHand => isHand)) continue;
                BoneWeight[] weights = sourceMesh.boneWeights;
                if (weights.Length != sourceMesh.vertexCount) continue;
                var remove = new bool[weights.Length];
                for (int vertex = 0; vertex < weights.Length; vertex++)
                {
                    BoneWeight weight = weights[vertex];
                    float hand = (handBones[weight.boneIndex0] ? weight.weight0 : 0f) +
                        (handBones[weight.boneIndex1] ? weight.weight1 : 0f) +
                        (handBones[weight.boneIndex2] ? weight.weight2 : 0f) +
                        (handBones[weight.boneIndex3] ? weight.weight3 : 0f);
                    remove[vertex] = hand > .55f;
                }
                Mesh fitted = null;
                for (int part = 0; part < sourceMesh.subMeshCount; part++)
                {
                    if (sourceMesh.GetTopology(part) != MeshTopology.Triangles) continue;
                    int[] triangles = sourceMesh.GetTriangles(part);
                    var remaining = new List<int>(triangles.Length);
                    for (int i = 0; i < triangles.Length; i += 3)
                    {
                        int a = triangles[i], b = triangles[i + 1], c = triangles[i + 2];
                        if (remove[a] && remove[b] && remove[c]) continue;
                        remaining.Add(a);
                        remaining.Add(b);
                        remaining.Add(c);
                    }
                    if (remaining.Count == triangles.Length) continue;
                    if (fitted == null) fitted = Instantiate(sourceMesh);
                    fitted.SetTriangles(remaining, part, false);
                }
                if (fitted == null) continue;
                fitted.name = sourceMesh.name + " (closed fists)";
                handSkinMeshes.Add(skin, (sourceMesh, fitted));
                skin.sharedMesh = fitted;
            }
        }

        private ContinuousSleeve CreateSleeve(string hand)
        {
            var profile = Resources.Load<TextAsset>(SleeveProfileResource + hand);
            return new ContinuousSleeve(foreground, sleeveMaterial, profile);
        }

        private void OnDestroy()
        {
            if (sleeveMaterial != null) Destroy(sleeveMaterial);
            foreach (var motion in new[] { leftMotion, rightMotion })
            {
                if (motion.AvatarGlove != null)
                {
                    motion.AvatarGlove.SetActive(false);
                    Destroy(motion.AvatarGlove);
                }
                if (motion.SolidMaterials != null)
                    foreach (var material in motion.SolidMaterials) Destroy(material);
            }
            if (bodyRenderers != null)
                for (int i = 0; i < bodyRenderers.Length; i++)
                    if (bodyRenderers[i] != null) bodyRenderers[i].forceRenderingOff = originalRenderStates[i];
            foreach (var pair in handSkinMeshes)
            {
                if (pair.Key != null && pair.Key.sharedMesh == pair.Value.fitted)
                    pair.Key.sharedMesh = pair.Value.original;
                Destroy(pair.Value.fitted);
            }
            if (overlayMaterial != null) Destroy(overlayMaterial);
            if (traceGloveMaterial != null) Destroy(traceGloveMaterial);
            leftMotion.Sleeve?.Dispose();
            rightMotion.Sleeve?.Dispose();
            if (foreground != null) Destroy(foreground.gameObject);
        }

        private void Update()
        {
            if (!Available) return;
            var guide = source.Status == "live" ? source.Adapter.Intercept : null;
            if (guide != null && guide.product_round && lastIncomingMode != guide.incoming_balls)
            {
                lastIncomingMode = guide.incoming_balls;
                SetFirstPerson(true);
            }
            if (SwitchPressed) SetFirstPerson(!FirstPerson);
            if (FirstPerson && Keyboard.current?.bKey.wasPressedThisFrame == true)
                SetTrackingView(!showTracking);
        }

        private void LateUpdate()
        {
            if (FirstPerson) UpdateGloves();
        }

        private void SetFirstPerson(bool enabledView)
        {
            FirstPerson = enabledView;
            cameraBodyOffset = FirstPerson ? source.Adapter.BodyOffsetWorld : Vector3.zero;
            Vector3 position = FirstPerson ?
                (hasTrackedEye ? trackedEye : firstPosition + cameraBodyOffset) : thirdPosition;
            Quaternion rotation = FirstPerson ? (hasTrackedEye ? trackedRotation : firstRotation) : thirdRotation;
            sceneCamera.transform.SetPositionAndRotation(position, rotation);
            sceneCamera.fieldOfView = FirstPerson ? 58f : thirdFov;
            sceneCamera.nearClipPlane = FirstPerson ? .04f : thirdNearClip;
            feedback?.SetCameraBasePosition(position);

            for (int i = 0; i < bodyRenderers.Length; i++)
                bodyRenderers[i].forceRenderingOff =
                    FirstPerson || originalRenderStates[i] || replacedGloveRenderers.Contains(bodyRenderers[i]);
            if (leftMotion.AvatarGlove != null) leftMotion.AvatarGlove.SetActive(!FirstPerson);
            if (rightMotion.AvatarGlove != null) rightMotion.AvatarGlove.SetActive(!FirstPerson);
            foreground.gameObject.SetActive(FirstPerson);
            leftMotion.HasSleeveBend = rightMotion.HasSleeveBend = false;
            leftMotion.ObservedElbowAt = rightMotion.ObservedElbowAt = float.NegativeInfinity;
            leftMotion.RecoveringObservedElbow = rightMotion.RecoveringObservedElbow = false;
            leftMotion.PredictedElbowAt = rightMotion.PredictedElbowAt = float.NegativeInfinity;
            if (FirstPerson) UpdateGloves();
        }

        private void UpdateGloves()
        {
            InterceptGuidanceDto guide = source.Status == "live" ? source.Adapter.Intercept : null;
            float now = Time.unscaledTime;
            float dt = Mathf.Min(Time.unscaledDeltaTime, .05f);
            SnapshotPoseAdapter adapter = source.Adapter;
            UpdateEye(guide, adapter, dt);
            leftMotion.InteractionCenter = guide?.interaction_centers?.left;
            rightMotion.InteractionCenter = guide?.interaction_centers?.right;
            leftMotion.Shoulder = guide?.left_shoulder_m;
            leftMotion.Elbow = guide?.left_elbow_m;
            rightMotion.Shoulder = guide?.right_shoulder_m;
            rightMotion.Elbow = guide?.right_elbow_m;
            if (!PlaceReconstructedArm(leftGlove, leftMotion, -1f, guide?.arm_display?.left,
                adapter.LastSnapshotAt, now, dt))
                PlaceGlove(leftGlove, leftMotion, -1f, guide?.left_wrist_m, guide?.left_wrist_visual_m,
                    adapter.LastSnapshotAt, now, dt, adapter.SampleTimeS, adapter.SampleSequence);
            if (!PlaceReconstructedArm(rightGlove, rightMotion, 1f, guide?.arm_display?.right,
                adapter.LastSnapshotAt, now, dt))
                PlaceGlove(rightGlove, rightMotion, 1f, guide?.right_wrist_m, guide?.right_wrist_visual_m,
                    adapter.LastSnapshotAt, now, dt, adapter.SampleTimeS, adapter.SampleSequence);
            if (showTracking)
            {
                UpdateTrackingOverlay(leftMotion);
                UpdateTrackingOverlay(rightMotion);
            }
            if (source.HasGloveTiming)
                source.LogGloveTiming(
                    DescribeGlove(leftMotion, guide?.left_wrist_m, guide?.left_wrist_visual_m, now),
                    DescribeGlove(rightMotion, guide?.right_wrist_m, guide?.right_wrist_visual_m, now));
        }

        private void UpdateEye(InterceptGuidanceDto guide, SnapshotPoseAdapter adapter, float dt)
        {
            Vector3 oldBase = hasTrackedEye ? trackedEye : firstPosition + cameraBodyOffset;
            bool playingAtStation = guide?.product_round == true && guide.phase == "play";
            if (!playingAtStation && guide != null)
            {
                hasStation = false;
                lastStationSample = double.NegativeInfinity;
            }
            if ((adapter.Evidence != "synthetic" || guide?.incoming_balls == true) && guide?.control_mode != "keyboard")
            {
                Vector3? center = null;
                if (SnapshotProtocol.IsVector3(guide?.arm_display?.torso_m))
                    center = SnapshotProtocol.ToWorld(guide.arm_display.torso_m, source.poseCamera);
                else if (SnapshotProtocol.IsVector3(guide?.left_shoulder_m) &&
                    SnapshotProtocol.IsVector3(guide?.right_shoulder_m))
                {
                    Vector3 left = SnapshotProtocol.ToWorld(guide.left_shoulder_m, source.poseCamera);
                    Vector3 right = SnapshotProtocol.ToWorld(guide.right_shoulder_m, source.poseCamera);
                    float width = Vector3.Distance(left, right);
                    if (width >= .18f && width <= .62f && Mathf.Abs(left.y - right.y) < .22f)
                        center = (left + right) * .5f;
                }
                if (center.HasValue)
                {
                    Vector3 horizontal = Vector3.ProjectOnPlane(firstRotation * Vector3.forward, Vector3.up).normalized;
                    // Keep a lowered elbow in frame without changing the arm geometry or zooming out.
                    bool frameElbows = guide?.product_round == true;
                    Vector3 eye = center.Value + Vector3.up * (frameElbows ? .16f : .20f)
                        - horizontal * (frameElbows ? .31f : .25f);
                    trackedRotation = frameElbows
                        ? levelTrackingRotation * Quaternion.AngleAxis(3f, Vector3.right)
                        : levelTrackingRotation;
                    if (!hasTrackedEye) trackedEye = playingAtStation ? eye : oldBase;
                    hasTrackedEye = true;
                    if (playingAtStation)
                    {
                        // A reaching shoulder moves with the fist. Following that shoulder
                        // immediately can cancel or reverse a punch in camera space.
                        if (!hasStation)
                        {
                            stationEye = trackedEye;
                            hasStation = true;
                        }
                        bool observed = false;
                        if (guide.status == "RUNNING" && SnapshotProtocol.IsVector3(guide.left_shoulder_m) &&
                            SnapshotProtocol.IsVector3(guide.right_shoulder_m))
                        {
                            var left = SnapshotProtocol.ToWorld(guide.left_shoulder_m, source.poseCamera);
                            var right = SnapshotProtocol.ToWorld(guide.right_shoulder_m, source.poseCamera);
                            float width = Vector3.Distance(left, right);
                            observed = width >= .18f && width <= .62f && Mathf.Abs(left.y - right.y) < .22f;
                            if (observed)
                                ObserveStation((left + right) * .5f + eye - center.Value, adapter.SampleTimeS);
                        }
                        if (observed && adapter.Projectiles.Count == 0)
                            trackedEye = Vector3.MoveTowards(trackedEye, stationEye, .12f * dt);
                    }
                    else
                    {
                        Vector3 smoothed = Vector3.Lerp(trackedEye, eye, 1f - Mathf.Exp(-dt / .12f));
                        trackedEye = Vector3.MoveTowards(trackedEye, smoothed, .60f * dt);
                    }
                    sceneCamera.transform.rotation = Quaternion.RotateTowards(
                        sceneCamera.transform.rotation, trackedRotation, 48f * dt);
                }
            }
            cameraBodyOffset = adapter.BodyOffsetWorld;
            Vector3 newBase = hasTrackedEye ? trackedEye : firstPosition + cameraBodyOffset;
            if (newBase != oldBase)
            {
                sceneCamera.transform.position += newBase - oldBase;
                feedback?.SetCameraBasePosition(newBase);
            }
        }

        private void ObserveStation(Vector3 eye, double stamp)
        {
            if (stamp == lastStationSample) return;
            bool interrupted = stamp < lastStationSample || stamp - lastStationSample > .18;
            lastStationSample = stamp;
            if (interrupted || Vector3.Distance(candidateEye, eye) > .055f)
            {
                candidateEye = eye;
                candidateSince = stamp;
            }
            if (stamp - candidateSince >= .8 && Vector3.Distance(stationEye, candidateEye) >= .12f)
                stationEye = candidateEye;
        }

        private void SetTrackingView(bool visible)
        {
            showTracking = visible;
            foreach (GloveMotion motion in new[] { leftMotion, rightMotion })
            {
                motion.Sleeve.Transform.gameObject.SetActive(!visible);
                motion.Overlay.SetVisible(visible);
                motion.HandRenderer.sharedMaterials = visible ? motion.TraceMaterials : motion.SolidMaterials;
            }
        }

        private static void UpdateTrackingOverlay(GloveMotion motion)
        {
            motion.Overlay.Apply(motion.RenderShoulderWorld, motion.RenderElbowWorld, motion.VisibleWrist,
                motion.ArmMeasured);
        }

        private GUIStyle trackingTitleStyle;
        private GUIStyle trackingDetailStyle;

        private void OnGUI()
        {
            if (!FirstPerson || !showTracking || Event.current.type != EventType.Repaint) return;
            if (trackingTitleStyle == null)
            {
                trackingTitleStyle = new GUIStyle(GUI.skin.label) { fontSize = 13, fontStyle = FontStyle.Bold };
                trackingTitleStyle.normal.textColor = PresentationPalette.Paper;
                trackingDetailStyle = new GUIStyle(GUI.skin.label) { fontSize = 12 };
                trackingDetailStyle.normal.textColor = PresentationPalette.Muted;
            }
            var panel = new Rect(16f, Screen.height - 155f, 316f, 137f);
            Color previousColor = GUI.color;
            GUI.color = PresentationPalette.Tone(0x241D25, 242);
            GUI.DrawTexture(panel, Texture2D.whiteTexture);
            GUI.color = PresentationPalette.Brass;
            GUI.DrawTexture(new Rect(panel.x, panel.y, panel.width, 2f), Texture2D.whiteTexture);
            GUI.color = PresentationPalette.Rule;
            GUI.DrawTexture(new Rect(panel.center.x, panel.y + 31f, 1f, 57f), Texture2D.whiteTexture);
            GUI.color = previousColor;
            GUI.Label(new Rect(panel.x + 10f, panel.y + 5f, 130f, 20f), "Arm tracking", trackingTitleStyle);
            GUI.Label(new Rect(panel.x + 152f, panel.y + 5f, 160f, 20f), "B  Arms    V  Camera", trackingDetailStyle);
            DrawArmDiagram(new Rect(panel.x + 8f, panel.y + 26f, 150f, 63f), leftMotion);
            DrawArmDiagram(new Rect(panel.x + 158f, panel.y + 26f, 150f, 63f), rightMotion);
            GUI.Label(new Rect(panel.x + 11f, panel.y + 92f, 296f, 20f), TrackingLabel("L", leftMotion), trackingDetailStyle);
            GUI.Label(new Rect(panel.x + 11f, panel.y + 112f, 296f, 20f), TrackingLabel("R", rightMotion), trackingDetailStyle);
        }

        private void DrawArmDiagram(Rect area, GloveMotion motion)
        {
            Transform cameraTransform = sceneCamera.transform;
            Vector2 Project(Vector3 point)
            {
                Vector3 offset = cameraTransform.InverseTransformDirection(point - motion.RenderShoulderWorld);
                return new Vector2(.72f * offset.z + .70f * offset.x, -offset.y);
            }
            Vector2 elbow = Project(motion.RenderElbowWorld);
            Vector2 wrist = Project(motion.VisibleWrist);
            Vector2 lower = Vector2.Min(Vector2.zero, Vector2.Min(elbow, wrist));
            Vector2 upper = Vector2.Max(Vector2.zero, Vector2.Max(elbow, wrist));
            Vector2 extent = upper - lower;
            float scale = Mathf.Min(99f, Mathf.Min(
                (area.width - 14f) / Mathf.Max(.001f, extent.x),
                (area.height - 14f) / Mathf.Max(.001f, extent.y)));
            Vector2 shoulder = (area.size - (lower + upper) * scale) * .5f;
            elbow = shoulder + elbow * scale;
            wrist = shoulder + wrist * scale;
            Color previousColor = GUI.color;
            GUI.BeginGroup(area);
            GUI.color = motion.Overlay.DisplayedColor;
            DrawDiagramLink(shoulder, elbow);
            DrawDiagramLink(elbow, wrist);
            DrawDiagramJoint(shoulder, 5f);
            DrawDiagramJoint(elbow, 7f);
            DrawDiagramJoint(wrist, 5f);
            GUI.color = previousColor;
            GUI.EndGroup();
        }

        private static void DrawDiagramJoint(Vector2 point, float size) =>
            GUI.DrawTexture(new Rect(point.x - size * .5f, point.y - size * .5f, size, size), Texture2D.whiteTexture);

        private static void DrawDiagramLink(Vector2 start, Vector2 end)
        {
            Vector2 delta = end - start;
            Matrix4x4 matrix = GUI.matrix;
            GUIUtility.RotateAroundPivot(Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg, start);
            GUI.DrawTexture(new Rect(start.x, start.y - 1f, delta.magnitude, 2f), Texture2D.whiteTexture);
            GUI.matrix = matrix;
        }

        private static string TrackingLabel(string side, GloveMotion motion)
        {
            float elbow = Vector3.Angle(motion.ElbowWorld - motion.ShoulderWorld,
                motion.WorldPosition - motion.ElbowWorld);
            string wrist = motion.WristDepthM > 0f ? $"{motion.WristDepthM:F2} m" : "held";
            string state = motion.ReconstructionState ?? (motion.ArmMeasured ? "tracked" : "estimate");
            if (!motion.ArmInView) state += " / out of view";
            return $"{side}  wrist {wrist}    elbow {elbow:F0}°   {state}";
        }

        private bool PlaceReconstructedArm(Transform glove, GloveMotion motion, float side, ArmChainDto arm,
            float snapshotAt, float now, float dt)
        {
            bool recoveringGuard = motion.ReconstructionState == "guard";
            bool valid = arm != null && SnapshotProtocol.IsVector3(arm.wrist_m) &&
                SnapshotProtocol.IsVector3(arm.shoulder_m) && SnapshotProtocol.IsVector3(arm.elbow_m);
            if (!valid && motion.ReconstructionState == null) return false;
            if (!motion.Initialized)
            {
                motion.Initialized = true;
            }
            if (valid && (motion.ReconstructionState == null || snapshotAt > motion.SnapshotAt))
            {
                float interval = snapshotAt - motion.SnapshotAt;
                // A short, validated depth-only gap can use the ordinary
                // measured response when packets are arriving at normal cadence.
                bool shortDepthReturn = arm.short_depth_return && interval >= .008f && interval <= .085f;
                motion.BlendingReconstructedWrist |=
                    motion.ReconstructionState != "measured" && arm.wrist_state == "measured" && !shortDepthReturn;
                Vector3 target = SnapshotProtocol.ToWorld(arm.wrist_m, source.poseCamera);
                bool consecutive = motion.ReconstructionState == "measured" && arm.wrist_state == "measured" &&
                    interval >= .008f && interval <= .085f;
                Vector3 velocity = consecutive ? (target - motion.WorldTarget) / interval : Vector3.zero;
                // Keep the first unsupported return cautious. A second consistent
                // measurement can use the normal response, even if the glove is still behind.
                if (consecutive && velocity.sqrMagnitude <= 36f)
                    motion.BlendingReconstructedWrist = false;
                bool physicallyPlausible = velocity.sqrMagnitude > .20f && velocity.sqrMagnitude <= 25f;
                motion.CanLeadReconstructedWrist = physicallyPlausible && motion.ReconstructedVelocity.sqrMagnitude > .20f &&
                    Vector3.Dot(velocity.normalized, motion.ReconstructedVelocity.normalized) >= .90f;
                motion.ReconstructedVelocity = physicallyPlausible ? velocity : Vector3.zero;
                motion.WorldTarget = target;
                motion.ReconstructedShoulder = SnapshotProtocol.ToWorld(arm.shoulder_m, source.poseCamera);
                motion.ReconstructedElbow = SnapshotProtocol.ToWorld(arm.elbow_m, source.poseCamera);
                // The independently validated hinge can remain measured while the wrist or shoulder is occluded.
                if (source.Adapter.Intercept?.product_round == true && SnapshotProtocol.IsVector3(arm.observed_elbow_m))
                {
                    Vector3 observedElbow = SnapshotProtocol.ToWorld(arm.observed_elbow_m, source.poseCamera);
                    bool missedElbow = motion.SnapshotAt > motion.ObservedElbowAt ||
                        snapshotAt - motion.ObservedElbowAt > ObservedElbowHoldSeconds;
                    if (motion.HasSleeveBend && !float.IsNegativeInfinity(motion.ObservedElbowAt) && missedElbow)
                        motion.RecoveringObservedElbow = Vector3.Distance(motion.RenderElbowWorld, observedElbow) > .07f;
                    motion.ObservedElbowWorld = observedElbow;
                    motion.ObservedElbowShoulderOffset = observedElbow - motion.ReconstructedShoulder;
                    motion.ObservedElbowAt = snapshotAt;
                }
                else if (source.Adapter.Intercept?.product_round == true && SnapshotProtocol.IsVector3(arm.predicted_elbow_m))
                {
                    motion.PredictedElbowWorld = SnapshotProtocol.ToWorld(arm.predicted_elbow_m, source.poseCamera);
                    motion.PredictedElbowAt = snapshotAt;
                }
                motion.ReconstructedElbowWeight = arm.elbow_state == "measured" && arm.wrist_state == "measured" &&
                    arm.elbow_anchor_weight > 0f && arm.elbow_anchor_weight <= 1f ? arm.elbow_anchor_weight : 0f;
                motion.ReconstructedLengths = default;
                float[] lengths = arm.arm_lengths_m;
                float[] bend = arm.elbow_bend_dir;
                if (lengths != null && lengths.Length == 2 &&
                    lengths[0] >= .13f && lengths[0] <= .55f && lengths[1] >= .13f && lengths[1] <= .55f &&
                    SnapshotProtocol.IsVector3(bend))
                {
                    Vector3 direction = new Vector3(bend[0], -bend[1], bend[2]);
                    if (direction.sqrMagnitude > .25f && direction.sqrMagnitude < 2.25f)
                    {
                        motion.ReconstructedLengths = new Vector2(lengths[0], lengths[1]);
                        motion.ReconstructedBend = source.poseCamera.TransformDirection(direction.normalized);
                    }
                }
                motion.SnapshotAt = snapshotAt;
                motion.ReconstructionState = arm.wrist_state ?? "held";
                motion.WristDepthM = arm.wrist_state == "measured" ? arm.wrist_m[2] : -1f;
                motion.ArmMeasured = arm.wrist_state == "measured" && arm.elbow_state == "measured" &&
                    arm.shoulder_state == "measured";
                if (!motion.HasArm)
                {
                    motion.WorldPosition = motion.WorldTarget;
                    motion.ShoulderWorld = motion.ReconstructedShoulder;
                    motion.ElbowWorld = motion.ReconstructedElbow;
                    motion.ElbowAnchorWorld = motion.ReconstructedElbow;
                    motion.RenderedElbowWeight = motion.ReconstructedElbowWeight;
                    motion.HasArm = true;
                }
            }

            float age = Mathf.Max(0f, now - motion.SnapshotAt);
            motion.ObservedElbowAge = Mathf.Max(0f, now - motion.ObservedElbowAt);
            Vector3 wristGoal = motion.WorldTarget;
            Vector3 elbowGoal = motion.ReconstructedElbow;
            Vector3 shoulderGoal = motion.ReconstructedShoulder;
            if (age > .15f)
            {
                motion.ArmMeasured = false;
                motion.WristDepthM = -1f;
                motion.ReconstructionState = "held";
            }
            if (age > .25f)
            {
                Vector3 guard = sceneCamera.ViewportToWorldPoint(new Vector3(.5f + side * .21f, .20f, .40f));
                float returnFraction = Mathf.SmoothStep(0f, 1f, Mathf.Clamp01((age - .25f) / .25f));
                wristGoal = Vector3.Lerp(wristGoal, guard, returnFraction);
                elbowGoal += (wristGoal - motion.WorldTarget) * .42f;
                motion.ReconstructionState = "guard";
            }
            // A live stream can keep sending a stale world-space guard after the
            // person leaves. Packet age alone cannot detect that its anchor is behind the eye.
            float front = sceneCamera.nearClipPlane + GuardNearClipMargin;
            bool invalidGuard = motion.ReconstructionState == "guard" &&
                sceneCamera.transform.InverseTransformPoint(wristGoal).z <= front;
            if (invalidGuard)
            {
                var guard = sceneCamera.ViewportToWorldPoint(new Vector3(.5f + side * .21f, .20f, .40f));
                var move = guard - wristGoal;
                wristGoal = guard;
                if (arm?.elbow_state != "measured") elbowGoal += move;
                if (arm?.shoulder_state != "measured") shoulderGoal += move;
            }
            bool validReturn = recoveringGuard && motion.ReconstructionState == "measured" &&
                SnapshotProtocol.IsVector3(motion.InteractionCenter) &&
                sceneCamera.transform.InverseTransformPoint(wristGoal).z > front;
            if ((invalidGuard || validReturn) && sceneCamera.transform.InverseTransformPoint(motion.WorldPosition).z <= front)
            {
                // The old hand is already clipped. Re-anchor without dragging it
                // through the lens. A visible old hand keeps its ordinary bounded motion.
                motion.WorldPosition = wristGoal;
                motion.ElbowWorld = elbowGoal;
                motion.ShoulderWorld = shoulderGoal;
                motion.CenterOffset = motion.LastAnatomicalOffset = Vector3.zero;
                motion.RenderedArmAxis = motion.RenderedBend = Vector3.zero;
            }
            float alpha = 1f - Mathf.Exp(-dt / .016f);
            motion.BlendingReconstructedWrist &= motion.ReconstructionState == "measured" &&
                (motion.WorldPosition - wristGoal).sqrMagnitude > .035f * .035f;
            if (motion.ReconstructionState == "measured" && motion.CanLeadReconstructedWrist &&
                !motion.BlendingReconstructedWrist && age < .045f)
                wristGoal += Vector3.ClampMagnitude(motion.ReconstructedVelocity * Mathf.Min(.018f, age + dt), .025f);
            float wristAlpha = motion.BlendingReconstructedWrist ? 1f - Mathf.Exp(-dt / .035f) : alpha;
            float wristSpeed = motion.BlendingReconstructedWrist ? ReacquireSpeed : 6f;
            motion.WorldPosition = StepAnchor(motion.WorldPosition, wristGoal, wristAlpha, wristSpeed * dt);
            motion.ShoulderWorld = StepAnchor(motion.ShoulderWorld, shoulderGoal, alpha, 3f * dt);
            if (motion.ReconstructedLengths.x > 0f)
                SolveRenderedElbow(motion, dt, age <= HandHoldSeconds ? motion.ReconstructedElbowWeight : 0f);
            else
            {
                motion.ElbowWorld = StepAnchor(motion.ElbowWorld, elbowGoal, alpha, 4f * dt);
                motion.RenderedArmAxis = motion.RenderedBend = Vector3.zero;
                motion.RenderedElbowWeight = 0f;
                motion.ReachResidual = -1f;
            }
            Vector3 projected = sceneCamera.WorldToViewportPoint(motion.WorldPosition);
            motion.ArmInView = projected.z > 0f && projected.x >= 0f && projected.x <= 1f &&
                projected.y >= 0f && projected.y <= 1f;
            RenderGlove(glove, motion, side, dt);
            return true;
        }

        private static Vector3 StepAnchor(Vector3 current, Vector3 goal, float blend, float step)
        {
            return current + Vector3.ClampMagnitude((goal - current) * blend, step);
        }

        private static void SolveRenderedElbow(GloveMotion motion, float dt, float anchorWeight)
        {
            Vector3 reach = motion.WorldPosition - motion.ShoulderWorld;
            float span = reach.magnitude;
            Vector3 previousAxis = motion.RenderedArmAxis;
            Vector3 axis = span > .0001f ? reach / span : previousAxis;
            if (axis == Vector3.zero) axis = Vector3.forward;
            float upper = motion.ReconstructedLengths.x, lower = motion.ReconstructedLengths.y;
            float reachable = Mathf.Clamp(span, Mathf.Max(.0001f, Mathf.Abs(upper - lower)), upper + lower);
            float along = (upper * upper - lower * lower + reachable * reachable) / (2f * reachable);
            float height = Mathf.Sqrt(Mathf.Max(0f, upper * upper - along * along));
            Vector3 desired = Vector3.ProjectOnPlane(motion.ReconstructedBend, axis);
            Vector3 pole = previousAxis == Vector3.zero ? desired :
                Quaternion.FromToRotation(previousAxis, axis) * motion.RenderedBend;
            pole = Vector3.ProjectOnPlane(pole, axis);
            if (pole.sqrMagnitude < .0001f)
                pole = Vector3.Cross(axis, Mathf.Abs(axis.y) < .9f ? Vector3.up : Vector3.right);
            pole.Normalize();
            // At near-straight poses a noisy elbow can pick the opposite bend side.
            // Carry the visible pole through the straight segment and limit later rotation.
            if (desired.sqrMagnitude > .01f && height > .025f)
            {
                float step = 480f * dt * Mathf.InverseLerp(.025f, .10f, height);
                float turn = Mathf.Clamp(Vector3.SignedAngle(pole, desired, axis), -step, step);
                pole = Quaternion.AngleAxis(turn, axis) * pole;
            }
            Vector3 nominalOffset = along * axis + height * pole;
            if (anchorWeight > 0f)
            {
                motion.ElbowAnchorWorld = motion.RenderedElbowWeight > 0f
                    ? StepAnchor(motion.ElbowAnchorWorld, motion.ReconstructedElbow,
                        1f - Mathf.Exp(-dt / .024f), 3.5f * dt)
                    : motion.ReconstructedElbow;
            }
            motion.RenderedElbowWeight = Mathf.MoveTowards(motion.RenderedElbowWeight, anchorWeight, 10f * dt);
            // Blend around the shoulder so opposite elbow directions cannot
            // collapse the upper arm by lerping through its shoulder.
            Vector3 elbowOffset = motion.RenderedElbowWeight > 0f
                ? Vector3.Slerp(nominalOffset, motion.ElbowAnchorWorld - motion.ShoulderWorld, motion.RenderedElbowWeight)
                : nominalOffset;
            motion.ElbowWorld = motion.ShoulderWorld + elbowOffset;
            motion.RenderedArmAxis = axis;
            motion.RenderedBend = pole;
            motion.ReachResidual = Mathf.Abs(reachable - span);
        }

        private void PlaceGlove(Transform glove, GloveMotion motion, float side, float[] wrist,
            float[] visualWrist, float snapshotAt, float now, float dt, double sampleAt, int sequence)
        {
            Transform cameraTransform = sceneCamera.transform;
            // Return to the lower guard in the current image plane. Using a fixed depth
            // here pulls a tracked hand toward the lens during an occlusion.
            bool hadObservation = !float.IsNegativeInfinity(motion.MeasuredAt);
            float guardDepth = hadObservation
                ? Mathf.Max(.18f, cameraTransform.InverseTransformPoint(motion.WorldPosition).z)
                : (hasTrackedEye ? .44f : .60f);
            Vector3 guard = sceneCamera.ViewportToWorldPoint(new Vector3(.5f + side * .21f, .20f, guardDepth));
            if (!hadObservation) motion.WorldPosition = guard;
            if (!motion.Initialized)
            {
                motion.Initialized = true;
            }

            if (snapshotAt > motion.SnapshotAt)
            {
                motion.SnapshotAt = snapshotAt;
                bool observed = SnapshotProtocol.IsVector3(wrist);
                Vector3 target = observed ? SnapshotProtocol.ToWorld(wrist, source.poseCamera) : Vector3.zero;
                if (observed && AcceptWristReturn(motion, target, snapshotAt, sequence))
                {
                    SetMeasuredWrist(motion, target, snapshotAt, sampleAt, sequence);
                }
                else
                {
                    if (!observed) motion.PendingSequence = -1;
                    motion.Sequence = -1;
                    motion.Velocity = Vector3.zero;
                    motion.CanLead = false;
                    motion.Reacquiring = true;
                    if (snapshotAt - motion.MeasuredAt <= HandHoldSeconds &&
                        SnapshotProtocol.IsVector3(visualWrist))
                    {
                        Vector3 preview = SnapshotProtocol.ToWorld(visualWrist, source.poseCamera);
                        if (Vector3.Distance(preview, motion.WorldTarget) <= .12f)
                            motion.WorldTarget = preview;
                    }
                }
            }

            float age = Mathf.Max(0f, now - motion.MeasuredAt);
            bool hold = age <= HandHoldSeconds;
            if (!hold && KeepLastWristInWorld(motion))
            {
                // A per-hand observation gap does not mean the player lowered that arm.
                guard = motion.WorldTarget;
            }
            else if (!hold && !float.IsNegativeInfinity(motion.MeasuredAt))
            {
                // Keep the last input location as the reference during loss. A full
                // slide to the screen edge creates a large false excursion on recovery.
                Vector3 viewForward = cameraTransform.forward;
                Vector3 reference = motion.WorldTarget +
                    Vector3.Project(guard - motion.WorldTarget, viewForward);
                guard = reference + Vector3.ClampMagnitude(guard - reference, GuardSlideLimit);
            }
            Vector3 goal = hold ? motion.WorldTarget : guard;
            float speed = hold ? ReacquireSpeed : 2.1f;
            if (hold && motion.Reacquiring && motion.Sequence >= 0)
            {
                // Faster convergence is reserved for a measured wrist, not a preview
                // that only follows the image plane or a stale guard position.
                float remaining = Vector3.Distance(motion.WorldPosition, goal);
                speed = Mathf.Clamp(remaining / ReacquireResponseSeconds, ReacquireSpeed, ReacquireSpeedLimit);
            }
            if (hold && !motion.Reacquiring)
            {
                speed += motion.Velocity.magnitude;
                if (motion.CanLead)
                    goal += Vector3.ClampMagnitude(motion.Velocity * Mathf.Min(age, MaxLeadSeconds), MaxLeadDistance);
            }
            motion.WorldPosition = Vector3.MoveTowards(motion.WorldPosition, goal, speed * dt);
            if (hold && Vector3.Distance(motion.WorldPosition, motion.WorldTarget) <= .035f)
                motion.Reacquiring = false;
            UpdateArm(motion, side, wrist, snapshotAt, hold, dt);
            RenderGlove(glove, motion, side, dt);
        }

        private void RenderGlove(Transform glove, GloveMotion motion, float side, float dt)
        {
            bool hasSleeve = motion.HasSleeveBend;
            Vector3 oldElbow = motion.RenderElbowWorld;
            Vector3 oldShoulder = motion.RenderShoulderWorld;
            ArrangeFirstPersonArm(motion, side, dt);
            // Keep shoulder, elbow and wrist articulation anatomical. Move only the hand mesh
            // and sleeve cuff to the scoring center; keep the last wrist-to-fist offset through a gap.
            var guide = source?.Adapter?.Intercept;
            float[] wrist = side < 0f ? guide?.left_wrist_m : guide?.right_wrist_m;
            Vector3 offset = motion.LastAnatomicalOffset;
            bool hasCenter = SnapshotProtocol.IsVector3(motion.InteractionCenter);
            bool hasWrist = SnapshotProtocol.IsVector3(wrist);
            Vector3 contact = hasCenter ? SnapshotProtocol.ToWorld(motion.InteractionCenter, source.poseCamera) : Vector3.zero;
            if (hasCenter && hasWrist)
            {
                motion.LastAnatomicalOffset = contact - SnapshotProtocol.ToWorld(wrist, source.poseCamera);
                offset = Vector3.ClampMagnitude(contact - motion.WorldPosition, .16f);
            }
            else if (guide == null || !guide.product_round)
            {
                motion.LastAnatomicalOffset = offset = Vector3.zero;
            }
            // A verified finger cluster can measure the fist while wrist depth is missing.
            // Place only the visible fist and sleeve cuff there; retain the wrist's own tracking state.
            motion.CenterOffset = hasCenter && !hasWrist
                ? contact - motion.WorldPosition
                : Vector3.Lerp(motion.CenterOffset, offset, 1f - Mathf.Exp(-dt / .025f));
            Vector3 desired = motion.WorldPosition + motion.CenterOffset;
            FistObservation observation = !hasCenter ? FistObservation.Missing :
                hasWrist ? FistObservation.WithWrist : FistObservation.WithoutWrist;
            motion.FistHandoffRemaining = observation != motion.FistObservation
                ? FistHandoffSeconds : Mathf.Max(0f, motion.FistHandoffRemaining - dt);
            motion.FistObservation = observation;
            bool handoff = motion.FistHandoffRemaining > 0f || motion.FistStepLimited ||
                observation == FistObservation.WithoutWrist;
            motion.FistStepLimited = false;
            Vector3 visible = desired;
            if (guide?.product_round == true && motion.HasVisibleFist)
            {
                Vector3 priorView = sceneCamera.WorldToViewportPoint(motion.VisibleFist);
                float front = sceneCamera.nearClipPlane + .015f;
                if (priorView.z > front)
                {
                    float step = Mathf.Min(VisibleFistSpeed * dt, VisibleFistStep);
                    if (sceneCamera.WorldToViewportPoint(desired).z <= front)
                        visible = motion.VisibleFist;
                    else if (handoff)
                    {
                        visible = Vector3.MoveTowards(motion.VisibleFist, desired,
                            Mathf.Min(ReacquireSpeedLimit * dt, MaxFistHandoffStep));
                        if (observation == FistObservation.WithWrist)
                        {
                            float catchup = Mathf.Min(.02f, MeasuredFistCatchupSpeed * dt);
                            float errorLimit = Mathf.Max(MeasuredFistHandoffError,
                                Vector3.Distance(desired, contact) - catchup);
                            visible = contact + Vector3.ClampMagnitude(visible - contact, errorLimit);
                        }
                    }
                    visible = Vector3.MoveTowards(motion.VisibleFist, visible, step);
                    motion.FistStepLimited = (visible - desired).sqrMagnitude > 1e-8f;
                }
            }
            if (guide?.product_round == true && hasSleeve)
            {
                // An independent elbow already follows an absolute world-space limiter.
                // Only the camera-relative reconstruction needs a final displacement bound.
                if (float.IsNegativeInfinity(motion.ObservedElbowAt))
                    motion.RenderElbowWorld = Vector3.MoveTowards(oldElbow, motion.RenderElbowWorld,
                        Mathf.Min(VisibleElbowSpeed * dt, VisibleElbowStep));
                motion.RenderShoulderWorld = Vector3.MoveTowards(oldShoulder, motion.RenderShoulderWorld,
                    Mathf.Min(3f * dt, .04f));
            }
            motion.VisibleFist = visible;
            motion.HasVisibleFist = true;
            Quaternion rotation = FixedFistRotation(source.heroRoot.rotation, side);
            glove.SetPositionAndRotation(visible, rotation);
            motion.VisibleWrist = visible - rotation * Vector3.up * FistToSleeveSeat;
            if (!showTracking)
                motion.Sleeve.Apply(motion.RenderShoulderWorld, motion.RenderElbowWorld, glove);
        }

        internal static Quaternion FixedFistRotation(Quaternion bodyRotation, float side) =>
            bodyRotation * (side < 0f ? LeftGuard : RightGuard);

        private static Quaternion MakeBoxingGuard(float side)
        {
            // The mesh palm is +Z and the knuckle row is +Y. Aim the palm across the body and down.
            Vector3 palm = new Vector3(-side, -1f, 0f).normalized;
            Vector3 knuckles = Vector3.ProjectOnPlane(Vector3.forward + .48f * Vector3.up, palm).normalized;
            return Quaternion.LookRotation(palm, knuckles);
        }

        private void ArrangeFirstPersonArm(GloveMotion motion, float side, float dt)
        {
            Transform cameraTransform = sceneCamera.transform;
            float endpointTravel = Mathf.Max(
                Vector3.Distance(motion.ShoulderWorld, motion.SleeveEndpointShoulder),
                Vector3.Distance(motion.WorldPosition, motion.SleeveEndpointWrist));
            motion.SleeveEndpointShoulder = motion.ShoulderWorld;
            motion.SleeveEndpointWrist = motion.WorldPosition;
            Vector3 shoulder = cameraTransform.InverseTransformPoint(motion.ShoulderWorld);
            Vector3 elbow = cameraTransform.InverseTransformPoint(motion.ElbowWorld);
            Vector3 wrist = cameraTransform.InverseTransformPoint(motion.WorldPosition);
            float depth = Mathf.Clamp(shoulder.z, .16f, .25f);
            float halfWidth = Mathf.Clamp(Mathf.Abs(shoulder.x), .15f, .22f);
            float halfFovTangent = Mathf.Tan(sceneCamera.fieldOfView * .5f * Mathf.Deg2Rad);
            Vector3 sleeveShoulder = new Vector3(side * halfWidth, -depth * halfFovTangent - .092f, depth);
            Vector3 center = (sleeveShoulder + wrist) * .5f;
            Vector3 measuredSpan = wrist - shoulder;
            Vector3 sleeveSpan = wrist - sleeveShoulder;
            const float FoldedSpan = .05f, FullTransferSpan = .15f;
            float span = measuredSpan.magnitude;
            float sleeveLength = sleeveSpan.magnitude;
            float transferBlend = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(FoldedSpan, FullTransferSpan, span));

            // A nearly coincident shoulder and wrist cannot define a reliable
            // rotation. Carry the bend around their midpoint through the fold.
            Vector3 goal = center + .68f * (elbow - (shoulder + wrist) * .5f);
            float lowerEdgeSlope = .86f * halfFovTangent;
            float framedDepth = Mathf.Min(.50f, -goal.y / lowerEdgeSlope);
            goal.z = Mathf.Max(goal.z, Mathf.Max(sceneCamera.nearClipPlane + .015f, framedDepth));
            goal.y = Mathf.Max(goal.y, -goal.z * lowerEdgeSlope);
            if (span > FoldedSpan && sleeveLength > .0001f)
            {
                Vector3 displacement = elbow - shoulder;
                Vector3 along = Vector3.Project(displacement, measuredSpan);
                float ratio = sleeveLength / Mathf.Max(span, FullTransferSpan);
                Quaternion axes = Quaternion.FromToRotation(measuredSpan, sleeveSpan);
                Vector3 transferred = sleeveShoulder + axes *
                    (along * ratio + (displacement - along) * Mathf.Clamp(ratio, .70f, 1.40f));
                goal = Vector3.Lerp(goal, transferred, transferBlend);
            }

            // Limit changes in bend relative to the moving endpoints. The wrist
            // and shoulder remain responsive even when the sensor elbow jumps.
            Vector3 bendOffset = goal - center;
            // In a deep fold, the hand defines very little of the bend direction.
            // Allow the faster response when a measured elbow supports it.
            float foldedSpeed = Mathf.Lerp(2.4f, 6f, motion.RenderedElbowWeight);
            float bendSpeed = Mathf.Lerp(foldedSpeed, 6f, transferBlend);
            if (motion.ReconstructionState != null)
            {
                bool supported = motion.ArmMeasured && !motion.BlendingReconstructedWrist;
                // Restore the usual bend speed only after the measured chain
                // has been stable for a short interval after a hand-off.
                if (!supported)
                    motion.SleeveRecoveryWeight = 0f;
                else if (!motion.HasSleeveBend)
                    motion.SleeveRecoveryWeight = 1f;
                else
                    motion.SleeveRecoveryWeight = Mathf.MoveTowards(motion.SleeveRecoveryWeight, 1f, 5f * dt);
                float recoverySpeed = Mathf.Lerp(2.4f, 6f, motion.SleeveRecoveryWeight);
                bendSpeed = Mathf.Min(bendSpeed, recoverySpeed);
            }
            bool alreadyRendered = motion.HasSleeveBend;
            motion.SleeveBendOffset = alreadyRendered
                ? Vector3.MoveTowards(motion.SleeveBendOffset, bendOffset, bendSpeed * dt)
                : bendOffset;
            motion.HasSleeveBend = true;
            motion.RenderShoulderWorld = cameraTransform.TransformPoint(sleeveShoulder);
            Vector3 reconstructed = cameraTransform.TransformPoint(center + motion.SleeveBendOffset);
            bool independent = !float.IsNegativeInfinity(motion.ObservedElbowAt);
            if (!independent)
            {
                motion.SleeveElbowSource = "reconstructed";
                motion.RenderElbowWorld = reconstructed;
                return;
            }

            // Rotating an IK elbow with the wrist-to-sleeve axis moved a stationary
            // hinge up to 35 cm during folds. Keep a trusted hinge in capture space.
            // A brief depth gap must not let the wrist pick a new bend plane.
            if (motion.ObservedElbowAge <= ObservedElbowHoldSeconds)
            {
                bool observed = motion.SnapshotAt == motion.ObservedElbowAt && motion.ObservedElbowAge < .085f;
                bool afterPrediction = motion.PredictedElbowAt > motion.ObservedElbowAt;
                bool predicted = afterPrediction && motion.PredictedElbowAt == motion.SnapshotAt &&
                    motion.ObservedElbowAge - (motion.PredictedElbowAt - motion.ObservedElbowAt) < .085f;
                motion.SleeveElbowSource = observed ? "observed" : predicted ? "predicted" : "held";
                if (afterPrediction && !predicted) return; // Hold the last displayed forecast without snapping back.
                Vector3 goalWorld = predicted ? motion.PredictedElbowWorld : motion.ObservedElbowWorld;
                float tau = predicted ? .032f : .022f;
                float maxSpeed = predicted ? 2f : 2.8f;
                if (motion.RecoveringObservedElbow)
                {
                    if (Vector3.Distance(motion.RenderElbowWorld, goalWorld) <= .025f)
                        motion.RecoveringObservedElbow = false;
                    else
                        maxSpeed = ObservedElbowReturnSpeed;
                }
                motion.RenderElbowWorld = alreadyRendered
                    ? StepAnchor(motion.RenderElbowWorld, goalWorld, 1f - Mathf.Exp(-dt / tau), maxSpeed * dt)
                    : goalWorld;
                return;
            }
            motion.SleeveElbowSource = "reconstructed";
            // After a longer loss smoothly hand the visible hinge back to the anatomical solver.
            // In a deep fold the last observed bend is more stable than the shoulder-wrist axis.
            Vector3 retained = motion.ShoulderWorld + motion.ObservedElbowShoulderOffset;
            Vector3 fallback = Vector3.Lerp(retained, reconstructed, transferBlend);
            float speed = Mathf.Lerp(.45f, 1.25f,
                Mathf.InverseLerp(ObservedElbowHoldSeconds, .50f, motion.ObservedElbowAge));
            // A changing estimate alone should not pull a still sleeve at full speed.
            float step = Mathf.Min(speed * dt, .30f * dt + .75f * endpointTravel);
            motion.RenderElbowWorld = Vector3.MoveTowards(motion.RenderElbowWorld, fallback, step);
        }

        private bool AcceptWristReturn(GloveMotion motion, Vector3 target, float snapshotAt, int sequence)
        {
            bool shoulderObserved = SnapshotProtocol.IsVector3(motion.Shoulder);
            bool haveArmContext = shoulderObserved || !float.IsNegativeInfinity(motion.ArmMeasuredAt);
            bool largeReturn = source.Status == "live" && source.Adapter.Evidence != "synthetic" &&
                haveArmContext && !float.IsNegativeInfinity(motion.MeasuredAt) &&
                snapshotAt - motion.MeasuredAt > HandHoldSeconds &&
                Vector3.Distance(target, motion.WorldTarget) >= UnsupportedReturnDistance;
            bool confirmed = motion.PendingSequence >= 0 && sequence == motion.PendingSequence + 1 &&
                snapshotAt - motion.PendingAt <= ReturnConfirmationSeconds &&
                Vector3.Distance(target, motion.PendingPosition) <= ReturnAgreementDistance;
            bool currentArmSupportsReturn = largeReturn && shoulderObserved && TryObservedElbow(
                motion.Elbow, SnapshotProtocol.ToWorld(motion.Shoulder, source.poseCamera), target, out _);
            if (!largeReturn || confirmed || currentArmSupportsReturn)
            {
                motion.PendingSequence = -1;
                return true;
            }
            // Wait on a single distant wrist when the rest of its arm is unobserved.
            // The wrist remains at the last accepted visual target during this check.
            motion.PendingSequence = sequence;
            motion.PendingAt = snapshotAt;
            motion.PendingPosition = target;
            return false;
        }

        private bool TryObservedElbow(float[] point, Vector3 shoulder, Vector3 wrist, out Vector3 elbow)
        {
            elbow = Vector3.zero;
            if (!SnapshotProtocol.IsVector3(point)) return false;
            elbow = SnapshotProtocol.ToWorld(point, source.poseCamera);
            float upper = (elbow - shoulder).sqrMagnitude;
            float lower = (elbow - wrist).sqrMagnitude;
            return upper >= .012f && upper < .27f && lower >= .0056f && lower < .23f;
        }

        private void UpdateArm(GloveMotion motion, float side, float[] wrist, float snapshotAt, bool hold, float dt)
        {
            Transform view = sceneCamera.transform;
            Vector3 position = motion.WorldPosition;
            Vector3 projected = sceneCamera.WorldToViewportPoint(position);
            Vector3 shoulderGoal = sceneCamera.ViewportToWorldPoint(
                new Vector3(.5f + side * .31f, -.20f, Mathf.Max(.12f, projected.z - .36f)));
            Vector3 pole = view.TransformDirection(new Vector3(side * .40f, -1f, .08f));
            motion.WristDepthM = hold && motion.Sequence >= 0 && SnapshotProtocol.IsVector3(wrist) ? wrist[2] : -1f;
            motion.ArmInView = projected.z > sceneCamera.nearClipPlane &&
                projected.x >= 0f && projected.x <= 1f && projected.y >= 0f && projected.y <= 1f;
            motion.ArmMeasured = false;
            bool shoulderObserved = SnapshotProtocol.IsVector3(motion.Shoulder);
            if (shoulderObserved)
                shoulderGoal = SnapshotProtocol.ToWorld(motion.Shoulder, source.poseCamera);
            if (motion.WristDepthM > 0f && shoulderObserved &&
                TryObservedElbow(motion.Elbow, shoulderGoal, motion.WorldTarget, out Vector3 elbow))
            {
                motion.TrackedShoulder = shoulderGoal;
                motion.TrackedElbow = elbow;
                motion.ArmMeasuredAt = snapshotAt;
                motion.ArmMeasured = true;
            }
            bool retained = source.Status == "live" && !float.IsNegativeInfinity(motion.ArmMeasuredAt);
            if (retained && !shoulderObserved)
                shoulderGoal = motion.TrackedShoulder;
            if (retained) pole = motion.TrackedElbow - motion.TrackedShoulder;
            // Match the measured elbow exactly on settled frames. While a wrist
            // catches up, move part of its residual onto the elbow to keep the chain connected.
            Vector3 goalElbow = motion.ArmMeasured
                ? motion.TrackedElbow + (position - motion.WorldTarget) * .45f
                : retained && !hold ? motion.TrackedElbow
                : retained && snapshotAt - motion.ArmMeasuredAt <= HandHoldSeconds
                    ? motion.TrackedElbow + (shoulderGoal - motion.TrackedShoulder) * .5f
                    : SolveElbow(shoulderGoal, position, pole, -1f);
            motion.ShoulderWorld = motion.HasArm
                ? Vector3.MoveTowards(motion.ShoulderWorld, shoulderGoal, 3.0f * dt) : shoulderGoal;
            motion.ElbowWorld = motion.HasArm
                ? Vector3.MoveTowards(motion.ElbowWorld, goalElbow, 4.0f * dt) : goalElbow;
            motion.HasArm = true;
        }

        private static Vector3 SolveElbow(Vector3 shoulder, Vector3 wrist, Vector3 bend, float bendRatio)
        {
            Vector3 span = wrist - shoulder;
            Vector3 pole = Vector3.ProjectOnPlane(bend, span);
            float reach = span.magnitude;
            float defaultBend = Mathf.Clamp(.20f - .18f * reach, .055f, .135f);
            float bendDistance = bendRatio < 0f ? defaultBend :
                Mathf.Lerp(defaultBend, Mathf.Clamp(reach * bendRatio, .02f, .19f), .82f);
            return shoulder + .52f * span + pole.normalized * bendDistance;
        }

        private static void SetMeasuredWrist(GloveMotion motion, Vector3 position, float snapshotAt,
                                             double sampleAt, int sequence)
        {
            double interval = sampleAt - motion.SampleTime;
            bool contiguous = motion.Sequence >= 0 && sequence == motion.Sequence + 1 &&
                snapshotAt - motion.MeasuredAt <= HandHoldSeconds && interval >= .008 && interval <= .12;
            Vector3 velocity = contiguous ? (position - motion.WorldTarget) / (float)interval : Vector3.zero;
            bool reliable = contiguous && velocity.sqrMagnitude <= MaxObservedSpeed * MaxObservedSpeed;
            // A single jump or a direction change cannot start a display extrapolation.
            motion.CanLead = reliable && velocity.sqrMagnitude > .09f && motion.Velocity.sqrMagnitude > .09f
                && Vector3.Dot(velocity.normalized, motion.Velocity.normalized) >= .75f;
            motion.Reacquiring |= !reliable;
            motion.Velocity = reliable ? velocity : Vector3.zero;
            motion.WorldTarget = position;
            motion.MeasuredAt = snapshotAt;
            motion.SampleTime = sampleAt;
            motion.Sequence = sequence;
        }

        private GloveTimingState DescribeGlove(GloveMotion motion, float[] wrist, float[] preview, float now)
        {
            Vector3 hinge = source.poseCamera.InverseTransformPoint(motion.RenderElbowWorld);
            var result = new GloveTimingState
            {
                displayed_local_m = sceneCamera.transform.InverseTransformPoint(motion.VisibleFist),
                target_error_m = -1f,
                palm_rotation_error_deg = -1f,
                wrist_in_view = motion.ArmInView,
                arm_observed = motion.ArmMeasured,
                wrist_return_pending = motion.PendingSequence >= 0 && SnapshotProtocol.IsVector3(wrist),
                elbow_flexion_deg = Vector3.Angle(motion.ElbowWorld - motion.ShoulderWorld,
                    motion.WorldPosition - motion.ElbowWorld),
                elbow_local_m = sceneCamera.transform.InverseTransformPoint(motion.ElbowWorld),
                elbow_anchor_weight = motion.RenderedElbowWeight,
                sleeve_flexion_deg = Vector3.Angle(motion.RenderElbowWorld - motion.RenderShoulderWorld,
                    motion.WorldPosition - motion.RenderElbowWorld),
                sleeve_elbow_viewport = sceneCamera.WorldToViewportPoint(motion.RenderElbowWorld),
                sleeve_elbow_camera_m = new Vector3(hinge.x, -hinge.y, hinge.z),
                sleeve_elbow_source = motion.SleeveElbowSource,
                upper_arm_length_m = Vector3.Distance(motion.ShoulderWorld, motion.ElbowWorld),
                forearm_length_m = Vector3.Distance(motion.ElbowWorld, motion.WorldPosition),
                arm_reach_residual_m = motion.ReachResidual,
            };
            if (motion.ReconstructionState != null)
                result.state = motion.ReconstructionState;
            else if (motion.WristDepthM > 0f)
                result.state = "measured";
            else if (now - motion.MeasuredAt > HandHoldSeconds)
                result.state = KeepLastWristInWorld(motion) ? "held" : "guard";
            else
                result.state = SnapshotProtocol.IsVector3(preview) ? "preview" : "held";
            bool hasCenter = SnapshotProtocol.IsVector3(motion.InteractionCenter);
            if (hasCenter || (result.state == "measured" && SnapshotProtocol.IsVector3(wrist)) || result.state == "preview")
            {
                Vector3 target = hasCenter ? SnapshotProtocol.ToWorld(motion.InteractionCenter, source.poseCamera) :
                    result.state == "measured" ? SnapshotProtocol.ToWorld(wrist, source.poseCamera) : motion.WorldTarget;
                Vector3 delta = target - motion.VisibleFist;
                result.target_error_m = delta.magnitude;
                Vector3 cameraError = source.poseCamera.InverseTransformDirection(delta);
                result.target_error_camera_m = new Vector3(cameraError.x, -cameraError.y, cameraError.z);
            }
            return result;
        }

        private bool KeepLastWristInWorld(GloveMotion motion) =>
            source.Status == "live" && !float.IsNegativeInfinity(motion.MeasuredAt);
    }

    internal sealed class ArmTrackingOverlay
    {
        private readonly GameObject root;
        private readonly LineRenderer links;
        private readonly Renderer[] joints = new Renderer[3];
        private readonly MaterialPropertyBlock paint = new MaterialPropertyBlock();
        private readonly Color measuredColor;
        private Color displayedColor = new Color(.62f, .65f, .68f);

        public ArmTrackingOverlay(Transform parent, Material material, Color color)
        {
            root = new GameObject("Arm Tracking Overlay");
            root.transform.SetParent(parent, false);
            measuredColor = color;
            links = root.AddComponent<LineRenderer>();
            links.positionCount = joints.Length;
            links.useWorldSpace = true;
            links.startWidth = links.endWidth = .0085f;
            links.numCornerVertices = 4;
            links.numCapVertices = 4;
            links.sharedMaterial = material;
            for (int i = 0; i < joints.Length; i++)
            {
                var marker = GameObject.CreatePrimitive(PrimitiveType.Sphere);
                marker.name = new[] { "Shoulder", "Elbow", "Wrist" }[i];
                marker.transform.SetParent(root.transform, false);
                marker.transform.localScale = Vector3.one * (i == 1 ? .033f : .023f);
                marker.GetComponent<Collider>().enabled = false;
                joints[i] = marker.GetComponent<Renderer>();
                joints[i].sharedMaterial = material;
                joints[i].shadowCastingMode = ShadowCastingMode.Off;
            }
        }

        public void SetVisible(bool visible) => root.SetActive(visible);
        public Color DisplayedColor => displayedColor;

        public void Apply(Vector3 shoulder, Vector3 elbow, Vector3 wrist, bool measured)
        {
            links.SetPosition(0, shoulder);
            links.SetPosition(1, elbow);
            links.SetPosition(2, wrist);
            joints[0].transform.position = shoulder;
            joints[1].transform.position = elbow;
            joints[2].transform.position = wrist;
            Color goal = measured ? measuredColor : Color.Lerp(measuredColor, new Color(.62f, .65f, .68f), .48f);
            displayedColor = Color.Lerp(displayedColor, goal, 1f - Mathf.Exp(-Time.unscaledDeltaTime / .09f));
            paint.SetColor("_BaseColor", displayedColor);
            links.SetPropertyBlock(paint);
            foreach (Renderer marker in joints) marker.SetPropertyBlock(paint);
        }
    }
}
