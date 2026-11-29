// UI layout adaptations (MIT):
// Godot Menus Template, Copyright (c) 2022-present Marek Belski.
// https://github.com/Maaack/Godot-Menus-Template/blob/main/addons/maaacks_menus_template/base/nodes/menus/main_menu/main_menu.tscn
// https://github.com/Maaack/Godot-Menus-Template/blob/main/LICENSE.txt
// Godot default button colors: https://github.com/godotengine/godot/blob/4.4/scene/theme/default_theme.cpp
// PlayOverlay, Copyright (c) 2024-2026 Magic Zebra Ltd.
// https://playoverlay.com/docs/screens#score-bug
// https://github.com/MagicZebraLtd/playoverlay/blob/master/LICENSE
// Tabler, Copyright (c) 2018-2026 The Tabler Authors.
// https://preview.tabler.io/cards.html?theme=dark
// https://github.com/tabler/tabler/blob/dev/LICENSE

using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.UI;
using UnityEngine.UI;

namespace AngryGroupmates
{
    internal static class PresentationPalette
    {
        internal static Color Tone(uint rgb, byte alpha = 255) =>
            new Color32((byte)(rgb >> 16), (byte)(rgb >> 8), (byte)rgb, alpha);

        internal static readonly Color Ink = Tone(0x181419);
        internal static readonly Color Panel = Tone(0x241D25);
        internal static readonly Color Raised = Tone(0x342831);
        internal static readonly Color Rule = Tone(0x5A4853);
        internal static readonly Color Paper = Tone(0xF7EFE5);
        internal static readonly Color Muted = Tone(0xC1B1BA);
        internal static readonly Color Brass = Tone(0xDDB984);
        internal static readonly Color Wine = Tone(0x452B38);
        internal static readonly Color Positive = Tone(0x9FDBBD);
        internal static readonly Color Danger = Tone(0xF5A49D);

        internal static Font DisplayFont(Font fallback) =>
            Font.CreateDynamicFontFromOSFont(new[] { "Georgia", "Times New Roman" }, 42) ?? fallback;
    }

    /// <summary>
    /// Battle HUD built entirely at runtime: hearts, score, combo, timer, the
    /// evidence badge, connection status, a title screen and the game-over panel.
    ///
    /// Every number displayed here is copied from the Python snapshot. Unity
    /// never increments score or removes a heart by itself; it also shows the
    /// evidence label (live / recorded / synthetic) so the audience always knows
    /// where the data came from.
    /// </summary>
    public sealed partial class HudController : MonoBehaviour
    {
        [Header("Sprites (assigned by the P5 editor builder)")]
        public Sprite heartFullSprite;
        public Sprite heartEmptySprite;
        public Sprite titleSprite;
        public Sprite gameOverSprite;
        public Sprite panelSprite;

        [Tooltip("Show the title overlay when play starts. Off for HUD/game-over previews.")]
        public bool showTitleOnStart = true;

        // The three hearts are fixed by the game design.
        private const int HeartSlots = 3;
        private const float ProductResultActionTop = 356f;
        private const float ProductResultFooterTop = 334f;
        private const float ProductResultHintTop = 416f;
        private static readonly Color Ink = PresentationPalette.Tone(0x171717);
        private static readonly Color Panel = PresentationPalette.Tone(0x262626, 247);
        private static readonly Color Line = PresentationPalette.Tone(0x404040);
        private static readonly Color Ivory = PresentationPalette.Tone(0xF5F5F5);
        private static readonly Color Gold = PresentationPalette.Brass;
        private static readonly Color Muted = PresentationPalette.Tone(0xB5B5B5);
        private static readonly Color Blue = PresentationPalette.Tone(0xA2D9F0);
        private static readonly Color TablerBlue = PresentationPalette.Tone(0x066FD1);
        private static readonly Color TablerBlueHover = PresentationPalette.Tone(0x0864BC);
        private static readonly Color Teal = PresentationPalette.Positive;
        private static readonly Color Amber = PresentationPalette.Tone(0xFFCF88);
        private static readonly Color Alert = PresentationPalette.Danger;

        private static readonly Vector2 TopLeft = new Vector2(0f, 1f);
        private static readonly Vector2 TopCenter = new Vector2(.5f, 1f);
        private static readonly Vector2 BottomRight = new Vector2(1f, 0f);
        private static readonly Vector2 Center = new Vector2(.5f, .5f);

        private ISnapshotSource source;
        private Font uiFont;

        private readonly Image[] hearts = new Image[HeartSlots];
        private RectTransform evidencePanel;
        private RectTransform scorePanel;
        private RectTransform timerPanel;
        private Text scoreText;
        private Text scoreBreakdownText;
        private Text comboText;
        private Text timerText;
        private Text evidenceText;
        private Text statusText;
        private Image statusDot;
        private Text guidanceHeading;
        private Text guidanceText;
        private Text guidanceControls;
        private Image guidancePanel;
        private Image guidanceAccent;
        private float nextAimRepeat;
        private RectTransform resultPanel;
        private Image resultActionsRule;
        private Text resultHeading;
        private Text gameOverScoreText;
        private Text resultStats;
        private Text resultForm;
        private Text resultHitCount;
        private Text resultQuality;
        private Text resultSubscores;
        private RectTransform resultHitCard;
        private RectTransform resultFormCard;
        private RectTransform resultFormTrack;
        private RectTransform resultFormProgress;
        private Image restartFill;
        private Text restartText;
        private RectTransform replayButton;
        private Image replayFill;
        private Image rerunFill;
        private string replayRequestPath;
        private string rerunRequestPath;
        private float nextReplayPollAt;
        private Text targetMarker;
        private readonly Text[] depthPosts = new Text[4];
        private int cueWithHint = -1;
        private string confirmedHint = "";
        private string candidateHint;
        private float candidateSince;
        private float lastRunningAt = float.NegativeInfinity;
        private Text targetDepth;
        private readonly Text[] practiceRings = new Text[4];
        private readonly Text[] practiceLabels = new Text[4];
        private RectTransform markerCanvas;
        private Camera sceneCamera;
        private InterceptCameraView cameraView;
        private CameraPreviewOverlay previewOverlay;
        private RectTransform previewPanel;
        private RectTransform previewFrame;
        private RectTransform viewPanel;
        private Text viewText;

        private GameObject battleUi;
        private GameObject titleRoot;
        private GameObject gameOverRoot;
        private bool titleVisible;
        private bool gameOverVisible;
        private int titleDismissedAt = -1;
        private EventSystem menuEvents;
        private GameObject mainMenu;
        private GameObject menuDialog;
        private Button startButton;
        private Text titleStatus;
        private GameRuntimeHost runtimeHost;
        private Button menuReturnButton;
        private Button menuConfirmButton;
        private Button menuDialogSource;
        private Text menuDialogLabel;
        private Text menuDialogText;

        // Animated references for the result and heart-loss reactions.
        private RectTransform gameOverArtRect;
        private RectTransform gameOverScoreRect;

        // Active springs.  Kept in one list so a single Update advances every
        // UI punch with unscaled time (hit-stop/slow motion must not freeze it).
        private readonly List<ScalePunch> punches = new List<ScalePunch>();

        // Last authoritative heart count.  A decrease is a presentation cue
        // only; Python still owns the actual number of hearts.
        private int lastHearts = -1;

        /// <summary>
        /// One damped spring used as a scale punch.  The target starts at
        /// <see cref="StartScale"/>, overshoots 1, then settles back to 1;
        /// <see cref="WobbleDegrees"/> adds an optional decaying Z rotation.
        /// Purely visual, so it never reads or writes gameplay state.
        /// </summary>
        private sealed class ScalePunch
        {
            public RectTransform Target;
            public float StartScale;
            public float Duration;
            public float Frequency;
            public float Damping;
            public float WobbleDegrees;
            // Negative during the pre-roll delay, then counts up to Duration.
            public float Elapsed;
        }

        private void Start()
        {
            string[] commandLine = Environment.GetCommandLineArgs();
            runtimeHost = GameRuntimeHost.ForPlayer(commandLine);
            replayRequestPath = ReadRequestPath(commandLine, "--depthstrike-review-request");
            rerunRequestPath = ReadRequestPath(commandLine, "--depthstrike-rerun-request");
            if (replayRequestPath != null)
                Debug.Log("[SkeletonReplay] Embedded replay available.");
            sceneCamera = Camera.main;
            source = GetComponent<ISnapshotSource>();
            if (sceneCamera != null && source is UdpSnapshotSource udp)
            {
                cameraView = gameObject.AddComponent<InterceptCameraView>();
                cameraView.Initialize(sceneCamera, udp, GetComponent<BattleFeedbackSystem>());
            }
            uiFont = CreateUiFont();
            BuildUi();

            // The title can be suppressed for previews that need the HUD visible.
            titleVisible = showTitleOnStart || runtimeHost != null;
            titleRoot.SetActive(titleVisible);
            battleUi.SetActive(!titleVisible);
            gameOverRoot.SetActive(false);

            if (titleVisible) FocusMenuButton(startButton);
        }

        private void OnDestroy() => runtimeHost?.Dispose();

        private void Update()
        {
            if (SkeletonReplayView.ReturnedThisFrame) return;
            if (boxingReportOverlay.activeSelf)
            {
                UpdateBoxingReport();
                return;
            }
            UpdatePunches();

            if (titleVisible && menuDialog.activeSelf && Keyboard.current?.escapeKey.wasPressedThisFrame == true)
                CloseMenuDialog();

            // Sources can be added after this component in the editor.
            if (source == null)
            {
                source = GetComponent<ISnapshotSource>();
                if (source == null) return;
            }

            if (runtimeHost != null && !AdvanceStandaloneGame()) return;

            GameStatusSnapshot game = source.Adapter.Game;
            InterceptGuidanceDto guidance = source.Adapter.Intercept;
            bool completed = game.State == "lost" || game.State == "won";
            if (replayRequestPath != null && Time.unscaledTime >= nextReplayPollAt)
            {
                nextReplayPollAt = Time.unscaledTime + .1f;
                if (SkeletonReplayView.TryOpenEmbedded(replayRequestPath, completed)) return;
            }
            UpdateGuidance(source.Status, guidance, completed);
            bool playingRound = !IsPractice(guidance) && !(guidance?.product_round == true && guidance.status == "CALIBRATING");
            scoreText.enabled = comboText.enabled = timerText.enabled = playingRound;
            scorePanel.gameObject.SetActive(playingRound);
            evidencePanel.anchoredPosition = new Vector2(32f, playingRound ? -112f : -28f);
            bool canSwitchView = cameraView != null && cameraView.Available;
            viewPanel.gameObject.SetActive(canSwitchView);
            if (canSwitchView)
                viewText.text = cameraView.FirstPerson ? "第一人称    V 切换" : "第三人称    V 切换";

            // Start showing a DepthStrike round as soon as its authoritative stream arrives.
            // The title remains available for the original Unity sample and standalone preview.
            if (titleVisible && (completed || !string.IsNullOrEmpty(guidance?.status)))
            {
                HideTitle();
            }

            // Hearts: Python owns the count; fill the leftmost slots.
            for (int i = 0; i < HeartSlots; i++)
            {
                bool filled = i < game.Hearts;
                hearts[i].sprite = filled ? heartFullSprite : heartEmptySprite;
                hearts[i].enabled = hearts[i].sprite != null;
                hearts[i].color = filled ? Ivory : Muted;
            }

            // A decrease is only a presentation cue: the authoritative count
            // still comes from Python.  lastHearts starts at -1 so the first
            // snapshot initialises it without firing a punch.  The newly
            // emptied slot is the one at the new count (e.g. 3 -> 2 kills
            // index 2, the rightmost heart).
            int heartsNow = game.Hearts;
            if (lastHearts >= 0 && heartsNow < lastHearts)
            {
                PlayHeartLoss(Mathf.Clamp(heartsNow, 0, HeartSlots - 1));
            }
            lastHearts = heartsNow;

            var form = guidance?.strike_form;
            scoreText.text = game.Score.ToString();
            scoreBreakdownText.text = form?.enabled == true && form.scored
                ? $"命中 {game.Score - form.bonus}  +  动作 {form.bonus}" : "";
            comboText.text = "×" + game.Combo;
            int remaining = Mathf.Max(0, Mathf.CeilToInt(game.RemainingSeconds));
            timerText.text = $"{remaining / 60:00}:{remaining % 60:00}";
            timerText.color = game.RemainingSeconds > 0f && game.RemainingSeconds <= 10f ? Amber : Ivory;

            evidenceText.text = EvidenceLabel(source.Adapter.Evidence);
            statusText.text = completed ? "回合结束" : StatusLabel(source.Status);
            bool trackingUnavailable = source.Status == "live" && guidance?.status == "RUNNING" &&
                (guidance.body_tracking == "held" || guidance.body_tracking == "unavailable");
            if (trackingUnavailable)
            {
                statusText.text += " · 站位追踪暂不可用";
            }
            statusDot.color = completed ? Gold : source.Status == "disconnected" ? Alert
                : trackingUnavailable ? Amber : source.Status == "live" ? Teal : Muted;
            statusText.color = !completed && source.Status == "disconnected" ? Alert : Muted;

            if (source is UdpSnapshotSource inputSource && source.Status == "live" &&
                game.State == "playing" && !titleVisible && titleDismissedAt != Time.frameCount)
            {
                SendRoundInput(inputSource, guidance);
            }

            // The game-over panel is driven only by the authoritative state.
            if (completed != gameOverVisible)
            {
                gameOverVisible = completed;
                gameOverRoot.SetActive(completed);
                battleUi.SetActive(!titleVisible && !completed);

                // The result art punches in from small to full size.  The
                // panel is only ever shown by the authoritative state, so
                // this cannot desync from the visible overlay.
                if (completed) PlayGameOverIntro();
            }

            if (gameOverVisible)
                UpdateResults(game, guidance);
        }

        private void StartFromTitle()
        {
            if (runtimeHost == null)
            {
                HideTitle();
                return;
            }
            if (!(source is UdpSnapshotSource udp) || !udp.Listening || previewOverlay?.Listening != true)
            {
                titleStatus.text = "连接通道不可用。请关闭其他游戏窗口后重试。";
                return;
            }
            string error = runtimeHost.Start(udp.Port);
            if (error != null)
            {
                titleStatus.text = error;
                return;
            }
            source.Adapter.ResetEventHistory();
            replayRequestPath = runtimeHost.ReplayRequest;
            startButton.interactable = false;
            titleStatus.text = "正在连接相机与追踪…";
        }

        private bool AdvanceStandaloneGame()
        {
            string error = runtimeHost.PollError(titleVisible);
            if (error != null)
            {
                replayRequestPath = null;
                titleVisible = true;
                titleRoot.SetActive(true);
                gameOverVisible = false;
                gameOverRoot.SetActive(false);
                battleUi.SetActive(false);
                lastHearts = -1;
                startButton.interactable = true;
                titleStatus.text = error;
                FocusMenuButton(startButton);
            }
            return runtimeHost.Active && (!titleVisible || (source.Status == "live" &&
                source.Adapter.LastSnapshotAt >= runtimeHost.StartedAt && source.Adapter.Intercept != null));
        }

        private static string ReadRequestPath(string[] commandLine, string option)
        {
            int index = Array.IndexOf(commandLine, option);
            if (index < 0 || index + 1 >= commandLine.Length) return null;
            string path = commandLine[index + 1];
            return Path.IsPathFullyQualified(path) ? path : null;
        }

        private void UpdateResults(GameStatusSnapshot game, InterceptGuidanceDto guidance)
        {
            bool product = guidance?.product_round == true;
            bool showLegacyArt = !product && gameOverSprite != null;
            gameOverArtRect.gameObject.SetActive(showLegacyArt);
            resultHeading.gameObject.SetActive(!showLegacyArt);
            resultHeading.text = product ? ProductResultTitle(guidance) : game.State == "won" ? "挑战完成" : "挑战结束";
            resultHeading.color = guidance?.result == "qualified" ? Teal : Ivory;
            gameOverScoreText.text = game.Score.ToString();
            resultHitCard.gameObject.SetActive(product);
            resultFormCard.gameObject.SetActive(product);
            if (product)
            {
                resultHitCount.text = guidance.active_hits.ToString();
                resultStats.text = ProductResult(guidance);
                var form = guidance.strike_form;
                bool hasScore = HasFormScore(form, source.Adapter.Evidence);
                float quality = hasScore ? form.mean_quality : (guidance.active_hits > 0 ? 60f : 0f);
                resultQuality.text = $"{Mathf.RoundToInt(quality)} / 100";
                resultForm.text = ResultAssessment(guidance, game.Score, hasScore);
                resultSubscores.text = hasScore ? ResultSubscores(form.mean_subscores) : "";
                resultFormTrack.gameObject.SetActive(true);
                resultFormProgress.anchorMax = new Vector2(quality / 100f, 1f);
            }

            bool canRestart = source is UdpSnapshotSource && source.Status == "live" &&
                (guidance == null || !string.IsNullOrEmpty(guidance.control_mode));
            bool canReview = product && canRestart && replayRequestPath != null;
            bool canRerun = product && canRestart && rerunRequestPath != null;
            bool canReport = product && guidance.round_number > 0 && guidance.strike_form?.game_score == true &&
                replayRequestPath != null;
            float reportX = canReview ? 316f : 32f;
            float restartX = canReport ? reportX + 180f : reportX;
            restartText.text = product ? "Enter / R 再玩    C 换人校准" : "Enter 再玩";
            restartText.gameObject.SetActive(canRestart);
            restartFill.gameObject.SetActive(canRestart);
            restartFill.rectTransform.anchoredPosition =
                new Vector2(restartX, product ? -ProductResultActionTop : -98f);
            replayButton.gameObject.SetActive(canReview);
            boxingReportFill.gameObject.SetActive(canReport);
            boxingReportFill.rectTransform.anchoredPosition = new Vector2(reportX, -ProductResultActionTop);
            rerunFill.gameObject.SetActive(canRerun);
            rerunFill.rectTransform.anchoredPosition = new Vector2(restartX + 212f, -ProductResultActionTop);
            resultActionsRule.gameObject.SetActive(product && (canRestart || canReport));
            resultPanel.SetSizeWithCurrentAnchors(RectTransform.Axis.Vertical,
                product ? (canRestart || canReport ? 454f : 340f) : (canRestart ? 196f : 82f));
            restartText.rectTransform.anchoredPosition = new Vector2(32f, product ? -ProductResultHintTop : -158f);

            Mouse mouse = Mouse.current;
            bool hoverReview = canReview && MouseOver(replayFill, mouse);
            bool hoverReport = canReport && MouseOver(boxingReportFill, mouse);
            bool hoverRerun = canRerun && MouseOver(rerunFill, mouse);
            bool hoverRestart = canRestart && MouseOver(restartFill, mouse);
            replayFill.color = hoverReview ? TablerBlueHover : TablerBlue;
            boxingReportFill.color = hoverReport ? Line : Panel;
            rerunFill.color = hoverRerun ? Line : Panel;
            restartFill.color = hoverRestart ? Line : Panel;

            bool clicked = mouse?.leftButton.wasPressedThisFrame == true;
            if (clicked && hoverReport)
            {
                OpenBoxingReport(Path.GetDirectoryName(replayRequestPath), guidance.round_number);
                return;
            }
            if (clicked && (hoverReview || hoverRerun))
            {
                WriteReplayRequest(hoverReview ? replayRequestPath : rerunRequestPath);
                return;
            }

            if (!canRestart || !(source is UdpSnapshotSource udpSource) ||
                (cameraView != null && cameraView.Available && InterceptCameraView.SwitchPressed))
                return;
            Keyboard keys = Keyboard.current;
            if (product && keys?.cKey.wasPressedThisFrame == true)
                udpSource.RequestControl("recalibrate");
            else if ((clicked && hoverRestart) || keys?.enterKey.wasPressedThisFrame == true ||
                keys?.numpadEnterKey.wasPressedThisFrame == true || keys?.rKey.wasPressedThisFrame == true)
                udpSource.RequestRestart();
        }

        private static bool MouseOver(Image image, Mouse mouse) =>
            mouse != null && RectTransformUtility.RectangleContainsScreenPoint(
                image.rectTransform, mouse.position.ReadValue());

        private static void WriteReplayRequest(string path)
        {
            try
            {
                File.WriteAllText(path, string.Empty);
            }
            catch (Exception exception) when (exception is IOException || exception is UnauthorizedAccessException)
            {
                Debug.LogWarning($"[AngryGroupmates] Could not request the replay: {exception.Message}");
            }
        }

        private void LateUpdate()
        {
            if (previewPanel != null && previewPanel.gameObject.activeSelf)
            {
                float height = previewFrame.rect.height + 49f;
                if (!Mathf.Approximately(previewPanel.rect.height, height))
                    previewPanel.SetSizeWithCurrentAnchors(RectTransform.Axis.Vertical, height);
            }
            if (source is UdpSnapshotSource stream && stream.HasStreamTiming)
            {
                string view = cameraView != null && cameraView.Available
                    ? (cameraView.FirstPerson ? "first_person" : "third_person")
                    : "unavailable";
                stream.LogStreamHealth(view, previewOverlay?.DecodedFrameAgeSeconds ?? -1f,
                    Time.realtimeSinceStartup);
            }
            if (targetMarker == null) return;
            if (sceneCamera == null) sceneCamera = Camera.main;
            bool visible = TryPlaceTargetMarker();
            if (targetMarker.gameObject.activeSelf != visible) targetMarker.gameObject.SetActive(visible);
            targetDepth.gameObject.SetActive(visible && !string.IsNullOrEmpty(targetDepth.text));
            UpdatePracticeMarkers();
            UpdateDepthPosts();
        }

        private void UpdatePracticeMarkers()
        {
            InterceptGuidanceDto guide = source?.Adapter.Intercept;
            UdpSnapshotSource udp = source as UdpSnapshotSource;
            PracticeMarkerDto[] markers = guide?.practice?.markers;
            bool show = sceneCamera != null && udp != null && udp.poseCamera != null && udp.Status == "live" &&
                (guide?.status == "PRACTICE" || guide?.status == "CALIBRATING") && !titleVisible;
            for (int i = 0; i < practiceRings.Length; i++)
            {
                Vector2 position = Vector2.zero;
                PracticeMarkerDto marker = markers != null && i < markers.Length ? markers[i] : null;
                bool visible = show && marker != null && TryPlacePracticeMarker(marker, udp.poseCamera, out position);
                practiceRings[i].gameObject.SetActive(visible);
                practiceLabels[i].gameObject.SetActive(visible && !(guide.product_round && marker.name == "warmup"));
                if (!visible) continue;

                bool far = marker.name == "far";
                bool occupied = marker.name == guide.practice.left?.marker || marker.name == guide.practice.right?.marker;
                Color color = occupied ? Teal : far ? Blue : Gold;
                Text ring = practiceRings[i];
                Text label = practiceLabels[i];
                ring.rectTransform.anchoredPosition = position;
                ring.fontSize = far ? 76 : marker.name == "near" ? 42 : 56;
                ring.color = color;
                label.rectTransform.anchoredPosition = position + Vector2.up * (far ? 42f : -34f);
                label.text = marker.name == "warmup" ? (occupied ? "触到了" : "伸手试碰") : PracticeMarkerName(marker.name);
                label.color = color;
            }
        }

        private bool TryPlacePracticeMarker(PracticeMarkerDto marker, Transform poseCamera, out Vector2 position)
        {
            position = Vector2.zero;
            if (!SnapshotProtocol.IsVector3(marker.position)) return false;
            Vector3 world = SnapshotProtocol.ToWorld(marker.position, poseCamera);
            Vector3 viewport = sceneCamera.WorldToViewportPoint(world);
            if (viewport.z <= 0f || viewport.x < .05f || viewport.x > .95f ||
                viewport.y < .08f || viewport.y > .92f) return false;
            return RectTransformUtility.ScreenPointToLocalPointInRectangle(markerCanvas,
                sceneCamera.WorldToScreenPoint(world), null, out position);
        }

        private bool TryPlaceTargetMarker()
        {
            InterceptGuidanceDto guide = source?.Adapter.Intercept;
            if (guide?.status == "RUNNING") lastRunningAt = Time.unscaledTime;
            bool briefLoss = guide?.product_round == true && guide.status == "TRACKING LOST" &&
                Time.unscaledTime - lastRunningAt <= .18f;
            if (sceneCamera == null || titleVisible || gameOverVisible || source?.Status != "live" ||
                (guide?.status != "RUNNING" && !briefLoss))
            {
                cueWithHint = -1;
                return false;
            }

            // Intercept exposes one active target at a time. Project its authoritative
            // position so the player can still see where to reach behind the avatar.
            foreach (ProjectileSnapshot target in source.Adapter.Projectiles)
            {
                if (!target.Alive) continue;
                if (guide?.status == "RUNNING" && guide.strike_guide?.target_id == target.Id &&
                    guide.strike_guide.phase != "passed" && StrikeGuideView.HasAim(guide.strike_guide) &&
                    source is UdpSnapshotSource live && live.poseCamera != null)
                {
                    Vector3 aim = sceneCamera.WorldToViewportPoint(
                        SnapshotProtocol.ToWorld(guide.strike_guide.aim_m, live.poseCamera));
                    if (aim.z > 0f && aim.x > .02f && aim.x < .98f && aim.y > .02f && aim.y < .98f)
                        return false; // The world-space ring already marks the aim.
                }
                Vector3 screen = sceneCamera.WorldToScreenPoint(target.WorldPosition);
                if (screen.z <= 0f || !RectTransformUtility.ScreenPointToLocalPointInRectangle(
                    markerCanvas, screen, null, out Vector2 position)) return false;

                Rect bounds = markerCanvas.rect;
                const float margin = 42f;
                targetMarker.rectTransform.anchoredPosition = new Vector2(
                    Mathf.Clamp(position.x, bounds.xMin + margin, bounds.xMax - margin),
                    Mathf.Clamp(position.y, bounds.yMin + margin, bounds.yMax - margin));
                Vector3 edge = sceneCamera.WorldToScreenPoint(target.WorldPosition +
                    sceneCamera.transform.right * target.RadiusM);
                float diameter = 2f * Vector2.Distance(screen, edge) * bounds.width / Screen.width;
                StrikeCue cue = GetStrikeCue(guide);
                float minimumSize = cue == StrikeCue.None ? 24f : 36f;
                targetMarker.fontSize = Mathf.RoundToInt(Mathf.Clamp(diameter * 1.12f, minimumSize, 152f));
                targetMarker.color = cue switch
                {
                    StrikeCue.Approach => Blue,
                    StrikeCue.Ready => Teal,
                    StrikeCue.Tracking => Muted,
                    _ => guide.kind == "bomb" ? Alert : guide.layer == "far" ? Blue : Gold
                };
                targetMarker.text = cue == StrikeCue.Ready ? "◎" :
                    guide.product_round && guide.kind == "bomb" ? "◇" : "○";
                targetDepth.text = guide.product_round && guide.strike_required ? string.Empty :
                    guide.product_round ? StableProductHint(guide, target.Id, briefLoss) : TargetDepthText(guide);
                targetDepth.color = targetMarker.color;
                targetDepth.rectTransform.anchoredPosition = targetMarker.rectTransform.anchoredPosition -
                    Vector2.up * (targetMarker.fontSize * .42f + 14f);
                return true;
            }

            return false;
        }

        private enum StrikeCue { None, Approach, Prepare, Ready, Tracking }

        private StrikeCue GetStrikeCue(InterceptGuidanceDto guide)
        {
            if (cameraView?.FirstPerson != true || guide?.product_round != true || !guide.incoming_balls ||
                !guide.strike_required || guide.kind == "bomb")
                return StrikeCue.None;

            string phase = guide.strike_guide?.phase ?? guide.strike_phase;
            if (phase != "approach" && phase != "prepare" && phase != "ready") return StrikeCue.None;
            var centers = guide.interaction_centers;
            if (guide.status == "TRACKING LOST" || (guide.control_mode == "camera" &&
                !SnapshotProtocol.IsVector3(centers?.left) && !SnapshotProtocol.IsVector3(centers?.right)))
                return StrikeCue.Tracking;

            return phase == "ready" ? StrikeCue.Ready : phase == "prepare" ? StrikeCue.Prepare : StrikeCue.Approach;
        }

        private static string StrokeFeedback(string feedback) => feedback switch
        {
            "too_high" => "拳头高了 · 下一拳稍低一点",
            "too_low" => "拳头低了 · 下一拳稍高一点",
            "too_short" => "拳头没伸到 · 再向鸟前伸",
            "too_early" => "出拳早了 · 等击打圈亮起",
            "too_near" => "拳头越过鸟了 · 稍早收手",
            "too_left" => "拳头偏左 · 稍向右对准",
            "too_right" => "拳头偏右 · 稍向左对准",
            "needs_stroke" => "碰到飞鸟了 · 向它出拳才能击破",
            _ => null
        };

        private string StableProductHint(InterceptGuidanceDto guide, int id, bool briefLoss)
        {
            string layer = guide.levels < 2 ? "" : guide.layer == "far" ? "远层 · " : "近层 · ";
            string side = guide.feedback_hand == "left" ? "左" : guide.feedback_hand == "right" ? "右" : "";
            var centers = guide.interaction_centers;
            string hand = guide.feedback_hand ?? guide.hand;
            bool missing = briefLoss || (centers != null && !(hand switch
            {
                "left" => SnapshotProtocol.IsVector3(centers.left),
                "right" => SnapshotProtocol.IsVector3(centers.right),
                _ => SnapshotProtocol.IsVector3(centers.left) || SnapshotProtocol.IsVector3(centers.right)
            }));
            string next = guide.kind == "bomb" ? "避开炸弹" : missing ? "追踪中 · 让拳头入镜" : layer + (guide.feedback switch
            {
                "extend" => side + "手前伸", "retract" => side + "手收回", "aligned" => "深度到位",
                "off_axis" => "对准鸟身",
                "leave_target" => "先移出鸟道", _ => guide.strike_required ? "朝飞鸟出拳" : guide.incoming_balls ? "迎向飞鸟" : "对准飞鸟"
            });
            if (cueWithHint != id || guide.kind == "bomb" || missing ||
                (confirmedHint == layer + "深度到位" && guide.feedback != "aligned"))
            {
                cueWithHint = id; confirmedHint = next; candidateHint = next; candidateSince = Time.unscaledTime;
            }
            else if (!briefLoss)
            {
                if (next != candidateHint) { candidateHint = next; candidateSince = Time.unscaledTime; }
                else if (Time.unscaledTime - candidateSince >= .16f) confirmedHint = candidateHint;
            }
            return confirmedHint;
        }

        private void UpdateDepthPosts()
        {
            var live = source as UdpSnapshotSource;
            var guide = live?.Adapter.Intercept;
            bool playing = guide?.product_round == true && live.Status == "live" &&
                (guide.status == "RUNNING" || (guide.status == "TRACKING LOST" && Time.unscaledTime - lastRunningAt <= .18f)) &&
                !gameOverVisible && live.poseCamera != null;
            for (int i = 0; i < depthPosts.Length; i++)
            {
                bool far = i >= 2, left = i % 2 == 0;
                float[] anchor = far ? guide?.reference_far_m : guide?.reference_near_m;
                bool visible = playing && (!far || guide.levels >= 2) && SnapshotProtocol.IsVector3(anchor);
                if (visible)
                {
                    Vector3 point = SnapshotProtocol.ToWorld(anchor, live.poseCamera);
                    point += sceneCamera.transform.right * (left ? -.23f : .23f) - Vector3.up * .075f;
                    Vector3 screen = sceneCamera.WorldToScreenPoint(point);
                    visible = screen.z > 0f && screen.x >= 0f && screen.x < Screen.width &&
                        screen.y >= 0f && screen.y < Screen.height;
                    if (visible && RectTransformUtility.ScreenPointToLocalPointInRectangle(markerCanvas, screen, null, out var loc))
                        depthPosts[i].rectTransform.anchoredPosition = loc;
                }
                depthPosts[i].gameObject.SetActive(visible);
            }
        }

        private static string ProductResultTitle(InterceptGuidanceDto guide)
        {
            return guide.result == "qualified" ? "迎击达标" :
                guide.result == "out_of_hearts" ? "生命耗尽，下次记得避开炸弹" : "回合完成，下次试试主动迎击";
        }

        private static string ProductResult(InterceptGuidanceDto guide) => guide.strike_required
            ? $"击破  {guide.active_hits}     触雷  {guide.bombs_hit}"
            : $"迎击  {guide.active_hits}     格挡  {guide.blocks}     触雷  {guide.bombs_hit}";

        private static bool HasFormScore(StrikeFormSummaryDto form, string evidence) =>
            form?.enabled == true && IsQualityScore(form.mean_quality) &&
            (form.game_score && form.evaluated == form.total_strikes ||
                (evidence == "live" || evidence == "recorded") && form.scored &&
                form.evaluated > 0 && form.evaluated <= form.total_strikes);

        private static bool IsQualityScore(float value) => value >= 0f && value <= 100f;

        private static string ResultSubscores(StrikeFormSubscoresDto detail)
        {
            if (detail == null) return "";
            var values = new System.Collections.Generic.List<string>(3);
            if (IsQualityScore(detail.elbow_angle)) values.Add($"肘角 {Mathf.RoundToInt(detail.elbow_angle)}");
            if (IsQualityScore(detail.elbow_height)) values.Add($"肘高 {Mathf.RoundToInt(detail.elbow_height)}");
            if (IsQualityScore(detail.fist_trajectory)) values.Add($"拳路 {Mathf.RoundToInt(detail.fist_trajectory)}");
            return string.Join("    ", values);
        }

        private static string ResultAssessment(InterceptGuidanceDto guide, int score, bool hasScore)
        {
            var form = guide.strike_form;
            string count = $"有效击中 {guide.active_hits} 次";
            if (!hasScore) return $"{count}\n按有效命中计入基础分";
            if (form.game_score) return $"{count}\n动作分为本局命中动作均分";
            return $"{count}\n命中分 {score - form.bonus}   动作奖励 +{form.bonus}";
        }

        private static string TargetDepthText(InterceptGuidanceDto guide)
        {
            if (guide.kind == "bomb") return "避开炸弹";
            string side = guide.feedback_hand ?? guide.hand;
            float[] left = side == "right" ? null : guide.left_target_depth_delta_m;
            float[] right = side == "left" ? null : guide.right_target_depth_delta_m;
            bool hasLeft = left != null && left.Length == 1;
            bool hasRight = right != null && right.Length == 1;
            if (!hasLeft && !hasRight) return "";
            bool useLeft = hasLeft && (!hasRight || Mathf.Abs(left[0]) <= Mathf.Abs(right[0]));
            float delta = useLeft ? left[0] : right[0];
            string hand = useLeft ? "左手" : "右手";
            bool extend = delta > 0f;
            if (guide.feedback_hand == "left" || guide.feedback_hand == "right")
            {
                switch (guide.feedback)
                {
                    case "off_axis": return hand + " · 移向飞鸟";
                    case "leave_target": return hand + " · 移出飞鸟";
                    case "aligned": return hand + " · 深度到位";
                    case "extend": extend = true; break;
                    case "retract": extend = false; break;
                    default: return "";
                }
            }
            else if (Mathf.Abs(delta) <= .04f) return hand + " · 深度到位";
            return hand + (extend ? " · 前伸 " : " · 收手 ") +
                Mathf.RoundToInt(Mathf.Abs(delta) * 100f) + " cm";
        }

        private void SendRoundInput(UdpSnapshotSource input, InterceptGuidanceDto guide)
        {
            Keyboard keys = Keyboard.current;
            if (keys == null || string.IsNullOrEmpty(guide?.control_mode)) return;

            if (guide.product_round && keys.cKey.wasPressedThisFrame)
            {
                input.RequestControl("recalibrate");
                return;
            }
            if (keys.rKey.wasPressedThisFrame)
            {
                input.RequestControl("reset");
                return;
            }
            if (keys.spaceKey.wasPressedThisFrame)
            {
                input.RequestControl("pause");
                return;
            }

            if (guide.control_mode != "keyboard" || guide.status != "RUNNING") return;
            if (keys.digit1Key.wasPressedThisFrame || keys.numpad1Key.wasPressedThisFrame)
                input.RequestControl("reach_near");
            if (keys.digit2Key.wasPressedThisFrame || keys.numpad2Key.wasPressedThisFrame)
                input.RequestControl("reach_far");
            if (keys.digit3Key.wasPressedThisFrame || keys.numpad3Key.wasPressedThisFrame)
                input.RequestControl("reach_neutral");

            bool hold = keys.aKey.isPressed || keys.dKey.isPressed || keys.wKey.isPressed || keys.sKey.isPressed;
            bool initial = keys.aKey.wasPressedThisFrame || keys.dKey.wasPressedThisFrame ||
                           keys.wKey.wasPressedThisFrame || keys.sKey.wasPressedThisFrame;
            if (!hold || (!initial && Time.unscaledTime < nextAimRepeat)) return;
            nextAimRepeat = Time.unscaledTime + 0.12f;
            // The gameplay camera sees the player from behind. Its screen X
            // runs opposite to the capture camera X used by the bridge.
            if (keys.aKey.isPressed) input.RequestControl("aim_right");
            if (keys.dKey.isPressed) input.RequestControl("aim_left");
            if (keys.wKey.isPressed) input.RequestControl("aim_up");
            if (keys.sKey.isPressed) input.RequestControl("aim_down");
        }

        private void UpdateGuidance(string streamStatus, InterceptGuidanceDto guide, bool completed)
        {
            if (completed)
            {
                guidancePanel.gameObject.SetActive(false);
                return;
            }

            StrikeCue cue = GetStrikeCue(guide);
            string strikeInstruction = cue switch
            {
                StrikeCue.Approach => StrikeGuideView.HasAim(guide.strike_guide)
                    ? "瞄准击打圈 · 飞鸟正在接近" : "飞鸟接近中 · 看到双圈再出拳",
                StrikeCue.Prepare => "击打圈亮起 · 准备出拳",
                StrikeCue.Ready => "进入出拳距离 · 朝飞鸟出拳",
                StrikeCue.Tracking => "拳头追踪中 · 让手回到镜头范围",
                _ => "迎面飞鸟 · 飞近时朝它出拳"
            };
            if (guide?.status == "RUNNING" && cue != StrikeCue.Tracking)
                strikeInstruction = StrokeFeedback(guide.strike_guide?.feedback) ?? strikeInstruction;
            string message = streamStatus == "disconnected"
                ? "游戏输入已断开 · 请从启动器重新开始"
                : guide?.product_round == true && (guide.status == "RUNNING" ||
                    (guide.status == "TRACKING LOST" && Time.unscaledTime - lastRunningAt <= .18f))
                    ? (guide.kind == "bomb" ? "炸弹经过，收手避开" :
                       guide.next_kind == "bomb" && guide.next_target_s > 0f && guide.next_target_s <= 1.25f ? "炸弹将至，准备收手" :
                       guide.strike_required ? strikeInstruction :
                       guide.incoming_balls ? "迎面飞鸟 · 飞近时伸手拦截" :
                       WaveName(guide.wave == "depth" && guide.levels < 2 ? "crosswind" : guide.wave) +
                         (guide.levels < 2 ? " · 单层横移" : " · 看准近远层"))
                    : InterceptHint(guide);
            guidancePanel.gameObject.SetActive(!string.IsNullOrEmpty(message));
            string controls = "";
            if (!string.IsNullOrEmpty(message) && streamStatus != "disconnected" && !string.IsNullOrEmpty(guide?.control_mode))
            {
                controls = guide.control_mode == "keyboard"
                    ? "WASD 瞄准    1 近身    2 伸远    3 收手    空格暂停    R 重开"
                    : guide.product_round ? "空格暂停    R 重玩    C 换人校准"
                    : IsPractice(guide) ? "空格暂停／继续    R 重置参照" : "空格暂停／继续    R 重新校准";
            }
            (string heading, Color accent) = streamStatus == "disconnected" ? ("连接中断", Alert) : guide?.status switch
            {
                "CALIBRATING" => ("站位校准", guide.phase == "move_back" ? Amber : Blue),
                "WAITING FOR CAMERA" => ("等待相机", Amber),
                "TRACKING LOST" => ("恢复追踪", Amber),
                "PAUSED" => ("已暂停", Gold),
                "PRACTICE" => ("双手练习", Blue),
                _ when guide?.kind == "bomb" => ("炸弹警告", Alert),
                _ when cue == StrikeCue.Tracking => ("恢复追踪", Amber),
                _ when cue == StrikeCue.Ready => ("可以出拳", Teal),
                _ => ("迎击提示", Gold)
            };
            guidanceHeading.text = heading;
            guidanceHeading.color = accent;
            guidanceAccent.color = accent;
            guidanceText.text = message;
            guidanceControls.text = controls;
            guidancePanel.rectTransform.SetSizeWithCurrentAnchors(RectTransform.Axis.Vertical,
                string.IsNullOrEmpty(controls) ? 83f : 112f);
        }

        // Unity's JSON decoder can create an empty practice object for a round packet.
        private static bool IsPractice(InterceptGuidanceDto guide) =>
            guide?.phase == "practice" || guide?.status == "PRACTICE";

        private static string InterceptHint(InterceptGuidanceDto guide)
        {
            if (guide == null) return "";
            string leftDepth = WristDepthHint(guide.left_depth_warning);
            string rightDepth = WristDepthHint(guide.right_depth_warning);
            string depthHint = leftDepth != null && rightDepth != null ? "双手接近镜头，请站远一点"
                : leftDepth != null ? "左手 · " + leftDepth : rightDepth != null ? "右手 · " + rightDepth : null;
            if (IsPractice(guide))
            {
                if (guide.status == "WAITING FOR CAMERA") return CameraWaitHint(guide.timeout_reason);
                if (guide.status == "PAUSED") return "双手练习已暂停";
                if (leftDepth != null && rightDepth != null) return "双手练习 · " + depthHint;
                string left = PracticeHandLabel("左手", guide.practice?.left, guide.left_wrist_visual_m, leftDepth);
                string right = PracticeHandLabel("右手", guide.practice?.right, guide.right_wrist_visual_m, rightDepth);
                return $"双手练习 · 对准固定参照   {left}   ·   {right}";
            }
            if (depthHint != null && (guide.status == "CALIBRATING" || guide.status == "RUNNING" ||
                guide.status == "TRACKING LOST")) return depthHint;
            string hand = guide.hand == "left" ? "左手" : guide.hand == "right" ? "右手" : "手腕";
            switch (guide.status)
            {
                case "WAITING FOR CAMERA": return CameraWaitHint(guide.timeout_reason);
                case "PAUSED": return "回合暂停";
                case "TRACKING LOST":
                    string hint = WristDepthHint(guide.tracking_reason);
                    if (hint != null) return hand + " · " + hint;
                    if ((guide.hand == "left" && SnapshotProtocol.IsVector3(guide.left_wrist_visual_m)) ||
                        (guide.hand == "right" && SnapshotProtocol.IsVector3(guide.right_wrist_visual_m)))
                        return $"{hand}画面跟随中 · 等待深度测量";
                    if (guide.tracking_reason == "wrist_identity_ambiguous")
                        return "两手距离太近，请分开双手";
                    return $"{hand}追踪中断，请避开遮挡并让手腕重新入镜";
                case "CALIBRATING": return CalibrationHint(guide);
                case "RUNNING":
                    string wave = WaveName(guide.wave);
                    string target = TargetHint(guide, hand);
                    return string.IsNullOrEmpty(wave) ? target : wave + "   " + target;
                default: return "";
            }
        }

        private static string PracticeHandLabel(string label, PracticeHandDto hand, float[] preview, string boundary)
        {
            string hint = boundary ?? WristDepthHint(hand?.reason);
            if (hint != null) return label + " " + hint;
            if (SnapshotProtocol.IsVector3(preview)) return label + " 画面跟随 · 等待深度";
            if (hand?.state == "measured")
                return label + $" {hand.depth_m:0.00} m " + PracticeMarkerName(hand.marker);
            return label + (hand?.state == "rgb_only" ? " 等待深度" : " 等待入镜");
        }

        private static string WristDepthHint(string reason)
        {
            switch (reason)
            {
                case "below_depth_range": return "太近，请收手";
                case "near_limit": return "接近测深下限，请稍收回";
                case "above_depth_range": return "过远，请靠近";
                case "wrist_surface_ambiguous": return "手与身体重叠，请分开";
                default: return null;
            }
        }

        private static string PracticeMarkerName(string marker)
        {
            switch (marker)
            {
                case "left": return "左位";
                case "right": return "右位";
                case "near": return "中心近位";
                case "far": return "中心远位";
                default: return "";
            }
        }

        private static string CameraWaitHint(string reason)
        {
            switch (reason)
            {
                case "color_missing": return "等待彩色画面，回合已暂停";
                case "depth_missing": return "等待深度画面，回合已暂停";
                case "pair_delay": return "等待彩色与深度画面配对，回合已暂停";
                case "frame_order": return "相机帧顺序异常，等待恢复";
                default: return "等待相机画面，回合已暂停";
            }
        }

        private static string CalibrationHint(InterceptGuidanceDto guide)
        {
            switch (guide.phase)
            {
                case "move_back": return "手距镜头太近，收手或后退半步";
                case "verify_stance": return "保持上局站位，抬手继续";
                case "retry_reach": return "触达距离不足，请保持手腕入镜并重新前伸";
                case "retry_stance": return "请站稳，再将手腕放回近身位置";
                case "study_retry": return "当前站位无法分出两个深度，请调整站位后重试";
            }
            if (guide.product_round && guide.phase == "extend")
                return "放松收手，再向镜头前伸，慢速也可以";
            switch (guide.calibration)
            {
                case "missing": return "请让要使用的手腕入镜，等待有效深度";
                case "ready": return "用刚才的手向相机缓慢前伸，保持片刻";
                case "extend": return "保持当前伸手位置，直到飞鸟出现";
            }
            return guide.phase == "extend" ? "向相机缓慢前伸，保持片刻" : "将手腕放在近身的舒适位置，保持片刻";
        }

        private static string WaveName(string wave)
        {
            switch (wave)
            {
                case "warmup": return "热身";
                case "crosswind": return "横向飞行";
                case "depth": return "纵深拦截";
                case "finale": return "最后一波";
                default: return "";
            }
        }

        private static string TargetHint(InterceptGuidanceDto guide, string hand)
        {
            if (guide.kind == "bomb") return "炸弹出现，请避开";
            if (string.IsNullOrEmpty(guide.kind))
            {
                if (guide.next_kind == "bomb" && guide.next_target_s > 0f && guide.next_target_s <= 1.25f)
                    return "炸弹将至，请收手";
                return guide.next_target_s > 0f
                    ? $"下一只飞鸟将在 {guide.next_target_s:0.0} 秒后出现"
                    : "等待回合结算";
            }

            if (guide.feedback_hand == "left" || guide.feedback_hand == "right")
            {
                hand = guide.feedback_hand == "left" ? "左手" : "右手";
                if (string.IsNullOrEmpty(guide.feedback)) return hand + " · 等待深度";
            }

            string layer;
            switch (guide.layer)
            {
                case "near": layer = "近身"; break;
                case "far": layer = "伸远"; break;
                case "moving": layer = "移动"; break;
                case "approach": layer = "迎面飞来"; break;
                case "retreat": layer = "飞向远处"; break;
                default: layer = ""; break;
            }
            string action;
            switch (guide.feedback)
            {
                case "off_axis": action = "将手移向飞鸟"; break;
                case "extend":
                    action = guide.layer == "approach" ? "向前拦截，或等飞鸟靠近" : "再向前伸一点";
                    break;
                case "retract": action = "将手收回一点"; break;
                case "leave_target": action = "先将手移出飞鸟，再触碰"; break;
                default: action = "触碰飞鸟"; break;
            }
            string target = string.IsNullOrEmpty(layer) ? hand : $"{hand} · {layer}";
            if (guide.levels == 1) target += "（单层）";
            return $"{target}   {action}";
        }

        /// <summary>Maps the wire evidence value to a Chinese HUD label.</summary>
        private static string EvidenceLabel(string evidence)
        {
            switch (evidence)
            {
                case "live": return "实时";
                case "recorded": return "录像回放";
                case "synthetic": return "合成数据";
                default: return string.IsNullOrEmpty(evidence) ? "未知" : evidence;
            }
        }

        /// <summary>Maps the source status to a short HUD label.</summary>
        private static string StatusLabel(string status)
        {
            if (string.IsNullOrEmpty(status)) return "";
            if (status == "live") return "已连接";
            if (status == "disconnected") return "连接中断";
            if (status == "waiting for packets") return "等待数据";
            if (status.StartsWith("replaying")) return "录像回放中";
            if (status == "idle" || status == "listening") return "已连接";
            return status;
        }

        /// <summary>
        /// Builds a dynamic font from an installed CJK typeface. Bundling a font
        /// file would add a licensed asset to the repo, so the demo uses the
        /// system font on this machine and falls back to the legacy runtime font.
        /// </summary>
        private static Font CreateUiFont()
        {
            Font osFont = Font.CreateDynamicFontFromOSFont(
                new[] { "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial" }, 42);
            if (osFont != null) return osFont;
            return Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        }

        // ---------------------------------------------------------------
        // UI construction helpers
        // ---------------------------------------------------------------

        /// <summary>Creates the overlay canvas and every HUD widget.</summary>
        private void BuildUi()
        {
            // UI objects need RectTransforms from creation; a plain Transform
            // would make Image.rectTransform null.
            GameObject canvasObject = new GameObject("HUD Canvas", typeof(RectTransform));
            canvasObject.transform.SetParent(transform, false);

            Canvas canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            // Above the feedback flash (order 5) so counters survive the whiteout.
            canvas.sortingOrder = 10;
            canvasObject.AddComponent<GraphicRaycaster>();

            CanvasScaler scaler = canvasObject.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.screenMatchMode = CanvasScaler.ScreenMatchMode.Expand;

            RectTransform canvasRect = canvasObject.GetComponent<RectTransform>();
            RectTransform hudRoot = CreateRect("Battle HUD", canvasRect);
            Stretch(hudRoot);
            battleUi = hudRoot.gameObject;

            markerCanvas = hudRoot;
            targetMarker = CreateText("Target Marker", hudRoot, "○", 120, TextAnchor.MiddleCenter, Ivory, true);
            Place(targetMarker.rectTransform, Center, Center, Vector2.zero, new Vector2(220f, 220f));
            targetMarker.gameObject.SetActive(false);
            targetDepth = CreateText("Target Depth", hudRoot, "", 25, TextAnchor.MiddleCenter, Ivory, true);
            Place(targetDepth.rectTransform, Center, Center, Vector2.zero, new Vector2(270f, 38f));
            targetDepth.gameObject.SetActive(false);
            for (int i = 0; i < practiceRings.Length; i++)
            {
                Text ring = practiceRings[i] = CreateText("Practice Ring " + i, hudRoot, "○", 56,
                    TextAnchor.MiddleCenter, Ivory, true);
                Text label = practiceLabels[i] = CreateText("Practice Label " + i, hudRoot, "", 24,
                    TextAnchor.MiddleCenter, Ivory, true);
                Place(ring.rectTransform, Center, Center, Vector2.zero, new Vector2(90f, 90f));
                Place(label.rectTransform, Center, Center, Vector2.zero, new Vector2(150f, 40f));
                ring.gameObject.SetActive(false);
                label.gameObject.SetActive(false);
            }
            for (int i = 0; i < depthPosts.Length; i++)
            {
                bool far = i >= 2, left = i % 2 == 0;
                string label = far ? "远" : "近";
                depthPosts[i] = CreateText("Flight Depth Post " + i, hudRoot, left ? label + " ─" : "─ " + label,
                    21, TextAnchor.MiddleCenter, far ? Blue : Gold, true);
                Place(depthPosts[i].rectTransform, Center, Center, Vector2.zero, new Vector2(80f, 38f));
                depthPosts[i].gameObject.SetActive(false);
            }
            BuildEvidenceBadge(hudRoot);
            BuildCounters(hudRoot);
            BuildStatusLine(hudRoot);
            BuildGuidancePanel(hudRoot);
            BuildCameraPreview(hudRoot);
            BuildTitle(canvasRect);
            BuildGameOver(canvasRect);
            BuildBoxingReport(canvasRect);
        }

        private void BuildEvidenceBadge(RectTransform root)
        {
            evidencePanel = CreatePanel("Game and Evidence", root, TopLeft, TopLeft,
                new Vector2(32f, -112f), new Vector2(240f, 34f)).rectTransform;
            TopLabel("Game Name", evidencePanel, "愤怒的群友", 16, Ivory, 12f, 1f, 96f, 32f, true);
            PlaceAtTopLeft(CreateRule("Source Rule", evidencePanel, Line).rectTransform, 110f, 8f, 1f, 18f);
            evidenceText = TopLabel("Evidence Text", evidencePanel, "等待输入", 16, Muted, 122f, 1f, 108f, 32f);
        }

        // PlayOverlay's on-air score bug translates to one compact strip at the
        // upper left: color block, high-contrast score face, dark match clock.
        private void BuildCounters(RectTransform root)
        {
            scorePanel = CreateRule("Round Counters", root, Ink).rectTransform;
            PlaceAtTopLeft(scorePanel, 32f, 28f, 476f, 72f);
            var tag = CreateRule("Score Tag", scorePanel, PresentationPalette.Tone(0xAD2738));
            PlaceAtTopLeft(tag.rectTransform, 0f, 0f, 88f, 72f);
            CenterLabel("Score Label", tag.rectTransform, "得分", 22, Ivory, 0f, 0f, 88f, 72f, true);
            var scoreFace = CreateRule("Score Face", scorePanel, Ivory);
            PlaceAtTopLeft(scoreFace.rectTransform, 88f, 0f, 148f, 72f);
            scoreText = CenterLabel("Score", scoreFace.rectTransform, "0", 40, Ink, 5f, 0f, 138f, 72f, true);
            scoreText.resizeTextForBestFit = true;
            scoreText.resizeTextMinSize = 16;
            scoreText.resizeTextMaxSize = 40;
            scoreBreakdownText = CenterLabel("Score Breakdown", scoreFace.rectTransform, "", 14, Ink,
                4f, 53f, 140f, 17f);
            scoreBreakdownText.resizeTextForBestFit = true;
            scoreBreakdownText.resizeTextMinSize = 11;
            scoreBreakdownText.resizeTextMaxSize = 14;

            timerPanel = CreateRule("Time Remaining", scorePanel, Ink).rectTransform;
            PlaceAtTopLeft(timerPanel, 236f, 0f, 108f, 72f);
            timerText = CenterLabel("Timer", timerPanel, "01:00", 30, Ivory, 4f, 3f, 100f, 43f, true);
            CenterLabel("Time Label", timerPanel, "剩余时间", 15, Muted, 4f, 46f, 100f, 21f);

            var compactStats = CreateRule("Combo and Lives", scorePanel, Panel).rectTransform;
            PlaceAtTopLeft(compactStats, 344f, 0f, 132f, 72f);
            TopLabel("Combo Label", compactStats, "连击", 16, Ivory, 12f, 6f, 42f, 29f);
            comboText = TopLabel("Combo", compactStats, "×0", 22, Ivory, 57f, 6f, 68f, 29f, true);
            comboText.resizeTextForBestFit = true;
            comboText.resizeTextMinSize = 12;
            comboText.resizeTextMaxSize = 22;
            TopLabel("Lives Label", compactStats, "生命", 16, Ivory, 12f, 39f, 42f, 25f);
            for (int i = 0; i < HeartSlots; i++)
            {
                Image heart = CreateImage("Heart " + (i + 1), compactStats, heartEmptySprite);
                heart.preserveAspect = true;
                Place(heart.rectTransform, TopLeft, Center, new Vector2(66f + i * 22f, -52f),
                    new Vector2(22f, 22f));
                hearts[i] = heart;
            }

            viewPanel = CreatePanel("Camera View", root, BottomRight, BottomRight,
                new Vector2(-32f, 25f), new Vector2(200f, 34f)).rectTransform;
            viewText = CreateText("Camera View Label", viewPanel, "", 17, TextAnchor.MiddleCenter, Ivory);
            StretchWithPadding(viewText.rectTransform, 10f, 3f);
            viewPanel.gameObject.SetActive(false);
        }

        private void BuildGuidancePanel(RectTransform root)
        {
            guidancePanel = CreatePanel("Intercept Guidance", root, Vector2.zero, Vector2.zero,
                new Vector2(32f, 69f), new Vector2(808f, 112f));
            RectTransform sheet = guidancePanel.rectTransform;
            guidanceAccent = CreateRule("Guidance Accent", sheet, Gold);
            PlaceAtTopLeft(guidanceAccent.rectTransform, 15f, 16f, 16f, 2f);

            guidanceHeading = TopLabel("Guidance Heading", sheet, "", 17, Gold, 42f, 3f, 744f, 27f, true);
            guidanceText = TopLabel("Guidance Text", sheet, "", 27, Ivory, 16f, 31f, 776f, 44f, true);
            guidanceText.resizeTextForBestFit = true;
            guidanceText.resizeTextMinSize = 18;
            guidanceText.resizeTextMaxSize = 27;
            guidanceControls = TopLabel("Guidance Controls", sheet, "", 16, Muted, 16f, 79f, 776f, 24f);
            guidancePanel.gameObject.SetActive(false);
        }

        private void BuildStatusLine(RectTransform root)
        {
            RectTransform panel = CreatePanel("Connection Status", root, Vector2.zero, Vector2.zero,
                new Vector2(32f, 25f), new Vector2(360f, 34f)).rectTransform;
            statusDot = CreateRule("Connection Indicator", panel, Muted);
            PlaceAtTopLeft(statusDot.rectTransform, 14f, 13f, 8f, 8f);
            statusText = TopLabel("Stream Status", panel, "", 16, Muted, 31f, 2f, 318f, 30f);
        }

        private void BuildCameraPreview(RectTransform root)
        {
            previewPanel = CreatePanel("Camera Preview", root, BottomRight, BottomRight,
                new Vector2(-32f, 69f), new Vector2(308f, 257f)).rectTransform;
            TopLabel("Camera Label", previewPanel, "实时相机", 17, Ivory, 12f, 4f, 220f, 27f);
            PlaceAtTopLeft(CreateRule("Camera Indicator", previewPanel, Teal).rectTransform, 288f, 15f, 7f, 7f);
            previewFrame = CreateRect("Camera Frame", previewPanel);
            PlaceAtTopLeft(previewFrame, 10f, 31f, 288f, 216f);
            RawImage raw = previewFrame.gameObject.AddComponent<RawImage>();
            raw.raycastTarget = false;

            previewOverlay = gameObject.AddComponent<CameraPreviewOverlay>();
            previewOverlay.Initialize(previewPanel.gameObject, raw);
            previewPanel.gameObject.SetActive(false);
        }

        private void BuildTitle(RectTransform root)
        {
            // Maaack's main_menu.tscn places title/subtitle above a centered
            // vertical menu with focus capture. Keep the viewport behind it.
            RectTransform overlay = CreateOverlay("Title Overlay", root, PresentationPalette.Tone(0x000000, 112));
            titleRoot = overlay.gameObject;
            RectTransform menu = CreateRect("Main Menu", overlay);
            Stretch(menu);
            mainMenu = menu.gameObject;
            Text title = CreateText("TitleLabel", menu, "愤怒的群友", 72, TextAnchor.MiddleCenter, Ivory, true);
            title.fontStyle = FontStyle.Bold;
            Place(title.rectTransform, TopCenter, TopCenter, new Vector2(0f, -36f), new Vector2(960f, 101f));
            Text subtitle = CreateText("SubTitleLabel", menu, "DepthStrike", 36, TextAnchor.MiddleCenter, Ivory, true);
            Place(subtitle.rectTransform, TopCenter, TopCenter, new Vector2(0f, -138f), new Vector2(960f, 51f));
            RectTransform stack = CreateRect("MenuButtonsBoxContainer", menu);
            Place(stack, Center, Center, new Vector2(0f, -96f), new Vector2(270f, 288f));
            startButton = CreateMenuButton("NewGameButton", "开始游戏", stack, 0f, 0f, 270f);
            Button help = CreateMenuButton("OptionsButton", "操作说明", stack, 0f, 78f, 270f);
            Button credits = CreateMenuButton("CreditsButton", "制作信息", stack, 0f, 156f, 270f);
            Button exit = CreateMenuButton("ExitButton", "退出游戏", stack, 0f, 234f, 270f);
            startButton.onClick.AddListener(StartFromTitle);
            help.onClick.AddListener(() => OpenMenuDialog(help, "操作说明",
                "飞鸟接近时朝它出拳，遇到炸弹就收手。\nV 切换视角，空格暂停，R 重开。\n双圈出现时出拳，跟着屏幕提示完成站位校准。", false));
            credits.onClick.AddListener(() => OpenMenuDialog(credits, "制作信息",
                "主菜单 · Marek Belski / Godot Menus Template\n计分条 · Magic Zebra Ltd / PlayOverlay\n结算卡 · The Tabler Authors / Tabler", false));
            exit.onClick.AddListener(() => OpenMenuDialog(exit, "退出游戏", "确定要关闭游戏窗口？", true));
            if (runtimeHost != null)
            {
                titleStatus = CreateText("Tracking Status", menu, "", 22, TextAnchor.MiddleCenter, Ivory, true);
                Place(titleStatus.rectTransform, Center, Center, new Vector2(0f, -286f), new Vector2(800f, 56f));
            }

            RectTransform dialog = CreatePanel("Menu Dialog", overlay, Center, Center,
                Vector2.zero, new Vector2(720f, 310f)).rectTransform;
            menuDialog = dialog.gameObject;
            menuDialogLabel = CenterLabel("Dialog Title", dialog, "", 34, Ivory, 24f, 21f, 672f, 56f, true);
            menuDialogText = CenterLabel("Dialog Content", dialog, "", 24, Ivory, 30f, 93f, 660f, 130f);
            menuDialogText.lineSpacing = 1.3f;
            menuReturnButton = CreateMenuButton("BackButton", "返回主菜单", dialog, 225f, 232f, 270f);
            menuReturnButton.onClick.AddListener(CloseMenuDialog);
            menuConfirmButton = CreateMenuButton("ConfirmButton", "确认退出", dialog, 376f, 232f, 270f);
            menuConfirmButton.onClick.AddListener(() => Application.Quit());
            menuDialog.SetActive(false);

            if (Application.isPlaying)
            {
                menuEvents = EventSystem.current;
                if (menuEvents == null)
                {
                    var input = new GameObject("Title Inputs");
                    input.transform.SetParent(overlay, false);
                    menuEvents = input.AddComponent<EventSystem>();
                    input.AddComponent<InputSystemUIInputModule>().deselectOnBackgroundClick = false;
                    menuEvents.firstSelectedGameObject = startButton.gameObject;
                }
            }
        }

        private Button CreateMenuButton(string name, string label, RectTransform parent, float x, float y, float width)
        {
            Image fill = CreateRule(name, parent, Color.white);
            fill.raycastTarget = true;
            PlaceAtTopLeft(fill.rectTransform, x, y, width, 54f);
            Button button = fill.gameObject.AddComponent<Button>();
            button.targetGraphic = fill;
            ColorBlock colors = button.colors;
            colors.normalColor = PresentationPalette.Tone(0x1A1A1A, 153);
            colors.highlightedColor = PresentationPalette.Tone(0x393939, 153);
            colors.pressedColor = PresentationPalette.Tone(0x000000, 153);
            colors.selectedColor = PresentationPalette.Tone(0x4C4C4C, 210);
            button.colors = colors;
            CenterLabel("Button Label", fill.rectTransform, label, 25, Ivory, 0f, 0f, width, 54f);
            return button;
        }

        private void OpenMenuDialog(Button from, string heading, string content, bool confirm)
        {
            menuDialogSource = from;
            menuDialogLabel.text = heading;
            menuDialogText.text = content;
            menuConfirmButton.gameObject.SetActive(confirm);
            menuReturnButton.GetComponent<RectTransform>().anchoredPosition =
                new Vector2(confirm ? 74f : 225f, -232f);
            mainMenu.SetActive(false);
            menuDialog.SetActive(true);
            FocusMenuButton(menuReturnButton);
        }

        private void CloseMenuDialog()
        {
            menuDialog.SetActive(false);
            mainMenu.SetActive(true);
            FocusMenuButton(menuDialogSource);
        }

        private void FocusMenuButton(Button button)
        {
            if (menuEvents != null) menuEvents.SetSelectedGameObject(button.gameObject);
        }

        private void BuildGameOver(RectTransform root)
        {
            // Tabler .card-header/.card-body/.card-footer and compact .progress.
            RectTransform overlay = CreateOverlay("Game Over Overlay", root, PresentationPalette.Tone(0x000000, 154));
            resultPanel = CreatePanel("Round Results", overlay, Center, Center, Vector2.zero,
                new Vector2(916f, 454f)).rectTransform;
            TopLabel("Results Label", resultPanel, "回合结算", 18, Muted, 32f, 10f, 200f, 27f);
            resultHeading = TopLabel("Result Heading", resultPanel, "", 28, Ivory, 32f, 37f, 540f, 33f, true);
            TopLabel("Score Unit", resultPanel, "本局总分", 18, Muted, 674f, 14f, 92f, 54f);
            gameOverScoreText = TopLabel("Final Score", resultPanel, "", 36, Ivory, 768f, 14f, 116f, 54f, true);
            gameOverScoreText.alignment = TextAnchor.MiddleRight;
            gameOverScoreText.resizeTextForBestFit = true;
            gameOverScoreText.resizeTextMinSize = 16;
            gameOverScoreText.resizeTextMaxSize = 36;
            gameOverScoreRect = gameOverScoreText.rectTransform;

            Image art = CreateImage("Game Over Art", resultPanel, gameOverSprite);
            art.preserveAspect = true;
            PlaceAtTopLeft(art.rectTransform, 32f, 35f, 215f, 36f);
            gameOverArtRect = art.rectTransform;

            PlaceAtTopLeft(CreateRule("Header Divider", resultPanel, Line).rectTransform, 1f, 76f, 914f, 1f);
            resultHitCard = CreatePanel("Hits Card", resultPanel, TopLeft, TopLeft,
                new Vector2(32f, -96f), new Vector2(414f, 218f)).rectTransform;
            TopLabel("Hit Label", resultHitCard, "命中次数", 21, Muted, 22f, 14f, 370f, 30f, true);
            resultHitCount = TopLabel("Hit Count", resultHitCard, "", 57, Ivory, 22f, 46f, 370f, 72f, true);
            resultStats = TopLabel("Hit Summary", resultHitCard, "", 22, Ivory, 22f, 133f, 370f, 39f);

            resultFormCard = CreatePanel("Assessment Card", resultPanel, TopLeft, TopLeft,
                new Vector2(470f, -96f), new Vector2(414f, 218f)).rectTransform;
            TopLabel("Form Label", resultFormCard, "动作评估", 21, Muted, 22f, 14f, 370f, 30f, true);
            resultQuality = TopLabel("Form Score", resultFormCard, "", 53, Ivory, 22f, 45f, 370f, 66f, true);
            resultForm = TopLabel("Form Assessment", resultFormCard, "", 19, Muted, 22f, 113f, 370f, 54f);
            resultForm.alignment = TextAnchor.UpperLeft;
            resultSubscores = TopLabel("Form Subscores", resultFormCard, "", 19, Ivory, 22f, 168f, 370f, 30f);
            resultFormTrack = CreateRule("Form Progress Track", resultFormCard, Line).rectTransform;
            PlaceAtTopLeft(resultFormTrack, 1f, 210f, 412f, 7f);
            resultFormProgress = CreateRule("Form Progress", resultFormTrack, TablerBlue).rectTransform;
            Stretch(resultFormProgress);
            resultActionsRule = CreateRule("Actions Divider", resultPanel, Line);
            PlaceAtTopLeft(resultActionsRule.rectTransform, 1f, ProductResultFooterTop, 914f, 1f);

            replayFill = CreateResultAction("3D Replay Button", "查看三维骨架复盘", resultPanel, TablerBlue, 32f, 268f);
            replayButton = replayFill.rectTransform;
            restartFill = CreateResultAction("Restart Action", "再玩一局", resultPanel, Panel, 316f, 196f);
            boxingReportFill = CreateResultAction("Boxing Report Action", "拳击报告", resultPanel, Panel, 316f, 164f);
            rerunFill = CreateResultAction("Rerun Replay Button", "Rerun 复盘", resultPanel, Panel, 528f, 162f);
            replayButton.gameObject.SetActive(false);
            rerunFill.gameObject.SetActive(false);
            boxingReportFill.gameObject.SetActive(false);
            restartText = TopLabel("Restart Hint", resultPanel, "", 17, Muted, 32f, ProductResultHintTop, 852f, 27f);
            gameOverRoot = overlay.gameObject;
        }

        private Image CreateResultAction(string name, string label, RectTransform parent, Color color, float x, float width)
        {
            Image fill = CreateRule(name, parent, color);
            PlaceAtTopLeft(fill.rectTransform, x, ProductResultActionTop, width, 52f);
            Outline border = fill.gameObject.AddComponent<Outline>();
            border.effectColor = Line;
            border.effectDistance = new Vector2(1f, -1f);
            CenterLabel("Button Label", fill.rectTransform, label, 22, Ivory, 0f, 0f, width, 52f, true);
            return fill;
        }

        /// <summary>Hides the title screen; the battle keeps running behind it.</summary>
        private void HideTitle()
        {
            titleVisible = false;
            titleDismissedAt = Time.frameCount;
            titleRoot.SetActive(false);
            battleUi.SetActive(!gameOverVisible);
        }

        // ---------------------------------------------------------------
        // Elastic UI punches
        // ---------------------------------------------------------------

        private void PlayGameOverIntro()
        {
            PlayPunch(gameOverArtRect, .92f, 0f, .42f, 10f, 9f, 0f);
            PlayPunch(gameOverScoreRect, .9f, .04f, .44f, 10f, 9f, 0f);
        }

        /// <summary>
        /// Heart-loss reaction. The emptied slot squishes hard and wobbles;
        /// the remaining hearts do a smaller sympathetic bounce, staggered by
        /// distance so the row reacts like a single elastic object.  Only a
        /// presentation cue — Python already decided the heart is gone.
        /// </summary>
        private void PlayHeartLoss(int lostIndex)
        {
            for (int i = 0; i < HeartSlots; i++)
            {
                bool lost = i == lostIndex;
                float delay = 0.035f * Mathf.Abs(i - lostIndex);
                PlayPunch(hearts[i].rectTransform,
                    lost ? 0.55f : 0.82f,
                    delay,
                    0.7f,
                    lost ? 20f : 16f,
                    7.5f,
                    lost ? 10f : 0f);
            }
        }

        /// <summary>
        /// Starts (or restarts) a spring on one rect. Restarting replaces the
        /// previous punch for the same target so two reactions cannot fight
        /// over the scale. <paramref name="delay"/> lets related widgets move
        /// one after another.
        /// </summary>
        private void PlayPunch(RectTransform target, float startScale, float delay,
            float duration, float frequency, float damping, float wobbleDegrees)
        {
            if (target == null) return;

            // Drop any in-flight punch for this target, including its wobble,
            // then reset rotation so a replaced wobble cannot leave the UI
            // element permanently tilted.
            punches.RemoveAll(p => p.Target == target);
            target.localEulerAngles = Vector3.zero;
            target.localScale = new Vector3(startScale, startScale, 1f);

            punches.Add(new ScalePunch
            {
                Target = target,
                StartScale = startScale,
                Duration = duration,
                Frequency = frequency,
                Damping = damping,
                WobbleDegrees = wobbleDegrees,
                Elapsed = -delay,
            });
        }

        /// <summary>
        /// Advances every active spring by one frame. Uses unscaled time so
        /// the UI keeps moving during hit-stop and slow motion.
        /// </summary>
        private void UpdatePunches()
        {
            // Backwards so removing a finished punch never skips the next.
            for (int i = punches.Count - 1; i >= 0; i--)
            {
                ScalePunch punch = punches[i];
                punch.Elapsed += Time.unscaledDeltaTime;

                // Pre-roll: hold the target at its start scale so a staggered
                // widget visibly waits its turn instead of popping early.
                if (punch.Elapsed < 0f)
                {
                    punch.Target.localScale =
                        new Vector3(punch.StartScale, punch.StartScale, 1f);
                    continue;
                }

                float t = punch.Elapsed;

                // Finished: snap to identity so float drift cannot leave an
                // element imperceptibly off-size or rotated.
                if (t >= punch.Duration)
                {
                    punch.Target.localScale = Vector3.one;
                    punch.Target.localEulerAngles = Vector3.zero;
                    punches.RemoveAt(i);
                    continue;
                }

                // Damped spring. The cosine starts at 1 (target at its start
                // scale) and the exponential envelope decays the overshoot;
                // every zero crossing is one visible "boing".
                float envelope = Mathf.Exp(-punch.Damping * t);
                float scale = 1f - (1f - punch.StartScale)
                    * Mathf.Cos(punch.Frequency * t) * envelope;
                punch.Target.localScale = new Vector3(scale, scale, 1f);

                // Optional decaying wobble, fastest at the moment of impact.
                if (punch.WobbleDegrees > 0f)
                {
                    float angle = punch.WobbleDegrees * envelope
                        * Mathf.Sin(punch.Frequency * 1.5f * t);
                    punch.Target.localEulerAngles = new Vector3(0f, 0f, angle);
                }
            }
        }

        // ---------------------------------------------------------------
        // Low-level UI helpers
        // ---------------------------------------------------------------

        /// <summary>Creates a RectTransform under a parent.</summary>
        private static RectTransform CreateRect(string name, Transform parent)
        {
            GameObject go = new GameObject(name, typeof(RectTransform));
            RectTransform rect = go.GetComponent<RectTransform>();
            rect.SetParent(parent, false);
            return rect;
        }

        /// <summary>Creates a plain Image; null sprites render a solid color.</summary>
        private Image CreateImage(string name, Transform parent, Sprite sprite)
        {
            Image image = CreateRect(name, parent).gameObject.AddComponent<Image>();
            image.sprite = sprite;
            image.raycastTarget = false;
            return image;
        }

        private Image CreateRule(string name, Transform parent, Color color)
        {
            Image image = CreateImage(name, parent, null);
            image.color = color;
            return image;
        }

        private Image CreatePanel(string name, RectTransform parent, Vector2 anchor, Vector2 pivot,
            Vector2 position, Vector2 size)
        {
            Image frame = CreateRule(name, parent, Line);
            Place(frame.rectTransform, anchor, pivot, position, size);
            Image fill = CreateRule("Panel Fill", frame.rectTransform, Panel);
            StretchWithPadding(fill.rectTransform, 1f, 1f);
            return frame;
        }

        private RectTransform CreateOverlay(string name, RectTransform parent, Color color)
        {
            Image overlay = CreateRule(name, parent, color);
            Stretch(overlay.rectTransform);
            return overlay.rectTransform;
        }

        private Text TopLabel(string name, RectTransform parent, string content, int fontSize, Color color,
            float left, float top, float width, float height, bool bold = false)
        {
            Text text = CreateText(name, parent, content, fontSize, TextAnchor.MiddleLeft, color);
            if (bold) text.fontStyle = FontStyle.Bold;
            PlaceAtTopLeft(text.rectTransform, left, top, width, height);
            return text;
        }

        private Text CenterLabel(string name, RectTransform parent, string content, int fontSize, Color color,
            float left, float top, float width, float height, bool bold = false)
        {
            Text text = TopLabel(name, parent, content, fontSize, color, left, top, width, height, bold);
            text.alignment = TextAnchor.MiddleCenter;
            return text;
        }

        /// <summary>Creates a legacy UI Text using the shared dynamic font.</summary>
        private Text CreateText(string name, Transform parent, string content, int fontSize,
            TextAnchor anchor, Color color, bool outline = false)
        {
            Text text = CreateRect(name, parent).gameObject.AddComponent<Text>();
            text.font = uiFont;
            text.fontSize = fontSize;
            text.alignment = anchor;
            text.color = color;
            text.text = content;
            text.raycastTarget = false;
            text.supportRichText = false;

            if (outline)
            {
                Outline stroke = text.gameObject.AddComponent<Outline>();
                stroke.effectColor = PresentationPalette.Tone(0x181419, 240);
                stroke.effectDistance = new Vector2(2f, -2f);
            }
            return text;
        }

        private static void PlaceAtTopLeft(RectTransform rect, float left, float top, float width, float height)
        {
            Place(rect, TopLeft, TopLeft, new Vector2(left, -top), new Vector2(width, height));
        }

        /// <summary>Pins a rect to one anchor with an explicit pivot and size.</summary>
        private static void Place(RectTransform rect, Vector2 anchor, Vector2 pivot,
            Vector2 anchoredPosition, Vector2 size)
        {
            rect.anchorMin = anchor;
            rect.anchorMax = anchor;
            rect.pivot = pivot;
            rect.anchoredPosition = anchoredPosition;
            rect.sizeDelta = size;
        }

        /// <summary>Fills the parent rect.</summary>
        private static void Stretch(RectTransform rect)
        {
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = Vector2.zero;
            rect.offsetMax = Vector2.zero;
        }

        /// <summary>Fills the parent rect with a uniform inset.</summary>
        private static void StretchWithPadding(RectTransform rect, float horizontal, float vertical)
        {
            rect.anchorMin = Vector2.zero;
            rect.anchorMax = Vector2.one;
            rect.offsetMin = new Vector2(horizontal, vertical);
            rect.offsetMax = new Vector2(-horizontal, -vertical);
        }
    }
}
