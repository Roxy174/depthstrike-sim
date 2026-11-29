using System;
using System.IO;
using UnityEngine;
using UnityEngine.EventSystems;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.UI;
using UnityEngine.UI;

namespace AngryGroupmates
{
    public sealed partial class HudController
    {
        [Serializable]
        private sealed class BoxingReport
        {
            public int version;
            public int round_number;
            public int action_score;
            public int round_points;
            public bool synthetic;
            public string[] evaluation;
            public string practice_intro;
            public BoxingPractice[] practice;
            public BoxingHit[] hits;
            public string scope;
        }

        [Serializable]
        private sealed class BoxingPractice
        {
            public string heading;
            public string detail;
        }

        [Serializable]
        private sealed class BoxingHit
        {
            public int target_id;
            public string hand;
            public int score;
            public string basis;
        }

        private GameObject boxingReportOverlay;
        private Image boxingReportFill;
        private Text boxingReportScore;
        private Text boxingReportMeta;
        private ScrollRect boxingReportScroll;
        private Button boxingReportBack;
        private string pendingReportPath;
        private int reportRound;
        private float reportDeadline;
        private float reportNextPoll;

        private void BuildBoxingReport(RectTransform root)
        {
            RectTransform overlay = CreateOverlay("Boxing Report Overlay", root, PresentationPalette.Tone(0x000000, 194));
            boxingReportOverlay = overlay.gameObject;
            RectTransform panel = CreatePanel("Boxing Report", overlay, Center, Center, Vector2.zero,
                new Vector2(1120f, 860f)).rectTransform;
            TopLabel("Report Heading", panel, "拳击动作报告", 37, Ivory, 42f, 22f, 520f, 60f, true);
            boxingReportBack = CreateMenuButton("Back To Results", "返回结算", panel, 874f, 27f, 202f);
            boxingReportBack.onClick.AddListener(CloseBoxingReport);
            boxingReportScore = TopLabel("Report Score", panel, "", 56, Ivory, 42f, 112f, 326f, 72f, true);
            boxingReportMeta = TopLabel("Report Round", panel, "", 26, Muted, 368f, 117f, 704f, 62f);
            PlaceAtTopLeft(CreateRule("Report Divider", panel, Line).rectTransform, 42f, 200f, 1036f, 1f);

            Image viewport = CreateRule("Report Viewport", panel, Color.clear);
            viewport.raycastTarget = true;
            PlaceAtTopLeft(viewport.rectTransform, 42f, 224f, 1010f, 590f);
            viewport.gameObject.AddComponent<RectMask2D>();
            boxingReportScroll = viewport.gameObject.AddComponent<ScrollRect>();
            boxingReportScroll.viewport = viewport.rectTransform;
            boxingReportScroll.horizontal = false;
            boxingReportScroll.movementType = ScrollRect.MovementType.Clamped;
            boxingReportScroll.scrollSensitivity = 44f;

            RectTransform content = CreateRect("Report Sections", viewport.rectTransform);
            content.anchorMin = new Vector2(0f, 1f);
            content.anchorMax = Vector2.one;
            content.pivot = new Vector2(.5f, 1f);
            content.sizeDelta = Vector2.zero;
            content.anchoredPosition = Vector2.zero;
            var layout = content.gameObject.AddComponent<VerticalLayoutGroup>();
            layout.spacing = 9f;
            layout.padding = new RectOffset(0, 22, 4, 18);
            layout.childControlWidth = layout.childControlHeight = true;
            layout.childForceExpandWidth = true;
            layout.childForceExpandHeight = false;
            content.gameObject.AddComponent<ContentSizeFitter>().verticalFit = ContentSizeFitter.FitMode.PreferredSize;
            boxingReportScroll.content = content;

            Image track = CreateRule("Report Scroll Track", panel, Line);
            PlaceAtTopLeft(track.rectTransform, 1066f, 224f, 12f, 590f);
            track.raycastTarget = true;
            RectTransform slider = CreateRect("Report Scroll Area", track.rectTransform);
            Stretch(slider);
            Image handle = CreateRule("Report Scroll Handle", slider, Muted);
            Stretch(handle.rectTransform);
            handle.raycastTarget = true;
            var scrollbar = track.gameObject.AddComponent<Scrollbar>();
            scrollbar.handleRect = handle.rectTransform;
            scrollbar.targetGraphic = handle;
            scrollbar.direction = Scrollbar.Direction.BottomToTop;
            boxingReportScroll.verticalScrollbar = scrollbar;
            boxingReportOverlay.SetActive(false);
        }

        private void OpenBoxingReport(string directory, int round)
        {
            reportRound = round;
            pendingReportPath = Path.Combine(directory, $"boxing-report-round-{round}.json");
            reportDeadline = Time.unscaledTime + 6f;
            reportNextPoll = Time.unscaledTime;
            boxingReportOverlay.SetActive(true);
            if (Application.isPlaying && EventSystem.current == null)
            {
                GameObject input = new GameObject("Report Inputs", typeof(EventSystem), typeof(InputSystemUIInputModule));
                input.transform.SetParent(boxingReportOverlay.transform, false);
            }
            boxingReportBack.Select();
            boxingReportScore.text = "";
            boxingReportMeta.text = $"第 {round} 局";
            ClearBoxingReportBody();
            ReportLine("正在生成本局报告…", 29, Ivory);
            UpdateBoxingReport();
        }

        private void CloseBoxingReport()
        {
            pendingReportPath = null;
            boxingReportOverlay.SetActive(false);
        }

        private void UpdateBoxingReport()
        {
            if (Keyboard.current?.escapeKey.wasPressedThisFrame == true)
            {
                CloseBoxingReport();
                return;
            }
            if (pendingReportPath == null || Time.unscaledTime < reportNextPoll) return;
            reportNextPoll = Time.unscaledTime + .15f;
            try
            {
                if (File.Exists(pendingReportPath))
                {
                    BoxingReport report = JsonUtility.FromJson<BoxingReport>(File.ReadAllText(pendingReportPath));
                    if (report == null || report.version != 1 || report.round_number != reportRound ||
                        report.evaluation == null || report.practice == null || report.hits == null)
                        throw new InvalidDataException("The report does not match this round.");
                    ShowBoxingReport(report);
                    pendingReportPath = null;
                    return;
                }
            }
            catch (Exception ex) when (ex is IOException || ex is ArgumentException || ex is UnauthorizedAccessException)
            {
                Debug.LogWarning($"[DepthStrike] Could not read the round report: {ex.Message}");
                reportDeadline = Time.unscaledTime;
            }
            if (Time.unscaledTime >= reportDeadline)
            {
                pendingReportPath = null;
                ClearBoxingReportBody();
                ReportLine("暂时无法打开这局报告。返回结算后可重试。", 29, Ivory);
            }
        }

        private void ShowBoxingReport(BoxingReport report)
        {
            ClearBoxingReportBody();
            boxingReportScore.text = $"{report.action_score} / 100";
            boxingReportMeta.text = $"第 {report.round_number} 局    击破 {report.hits.Length}    关卡积分 {report.round_points}";
            if (report.synthetic) ReportLine("本局使用合成动作。", 23, Muted);
            ReportLine("本局评估", 30, Ivory, true);
            foreach (string line in report.evaluation) ReportLine(line, 26, Ivory);
            ReportLine("拳击练习建议", 30, Ivory, true);
            if (!string.IsNullOrEmpty(report.practice_intro)) ReportLine(report.practice_intro, 26, Ivory);
            foreach (BoxingPractice item in report.practice)
            {
                ReportLine(item.heading, 26, Ivory, true);
                ReportLine(item.detail, 26, Ivory);
            }
            if (report.hits.Length > 0)
            {
                ReportLine("逐次得分", 30, Ivory, true);
                foreach (BoxingHit hit in report.hits)
                    ReportLine($"目标 {hit.target_id:D2}    {hit.hand}    {hit.score} 分    {hit.basis}", 24, Muted);
            }
            ReportLine(report.scope, 22, Muted);
            Canvas.ForceUpdateCanvases();
            LayoutRebuilder.ForceRebuildLayoutImmediate(boxingReportScroll.content);
            boxingReportScroll.verticalNormalizedPosition = 1f;
        }

        private void ClearBoxingReportBody()
        {
            foreach (Transform child in boxingReportScroll.content)
            {
                child.gameObject.SetActive(false);
                Destroy(child.gameObject);
            }
        }

        private void ReportLine(string content, int size, Color color, bool bold = false)
        {
            Text text = CreateText("Report Text", boxingReportScroll.content, content, size, TextAnchor.UpperLeft, color);
            text.lineSpacing = 1.17f;
            text.verticalOverflow = VerticalWrapMode.Overflow;
            if (bold) text.fontStyle = FontStyle.Bold;
        }
    }
}
