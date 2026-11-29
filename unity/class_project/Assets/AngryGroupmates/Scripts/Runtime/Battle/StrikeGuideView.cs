using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

namespace AngryGroupmates
{
    // One low-poly aim ring and one directly-under-the-bird ground reference.
    public sealed class StrikeGuideView : IDisposable
    {
        private readonly Transform root, ring, shadow, groundEdge;
        private readonly MeshFilter ringFilter;
        private readonly Mesh dashed, solid, disk, chevron;
        private readonly Material ringInk, shadowInk, edgeInk;
        private readonly Texture2D shadowFalloff;
        private readonly float groundHeight;
        private const float GroundEdgeY = .055f;
        private string lastPhase;
        private int lastTarget;
        private float phaseAt;
        private static readonly Color PreviewInk = new Color(.73f, .87f, .85f, .55f);
        private static readonly Color PrepareInk = new Color(1f, .78f, .31f, .96f);
        private static readonly Color ReadyInk = new Color(.60f, 1f, .83f, .98f);

        public StrikeGuideView(Transform owner, float groundHeight)
        {
            root = new GameObject("Strike Guide").transform;
            root.SetParent(owner, false);
            this.groundHeight = groundHeight;
            dashed = BuildShape("Dashed strike ring", .89f, true);
            solid = BuildShape("Solid strike ring", .88f, false);
            disk = BuildShape("Projected oval", 0f, false);
            chevron = BuildGroundEdge();
            ringInk = MakeMaterial("Strike guidance");
            shadowInk = MakeMaterial("Bird ground reference");
            shadowFalloff = BuildShadowFalloff();
            shadowInk.SetTexture("_BaseMap", shadowFalloff);
            shadowInk.SetColor("_BaseColor", new Color(.017f, .036f, .017f, .78f));
            edgeInk = MakeMaterial("Ground outside view");
            edgeInk.SetColor("_BaseColor", new Color(.91f, .90f, .73f, .90f));
            ringFilter = CreateShape("World Strike Ring", dashed, ringInk);
            ring = ringFilter.transform;
            shadow = CreateShape("Bird Ground Reference", disk, shadowInk).transform;
            shadow.rotation = Quaternion.Euler(90f, 0f, 0f);
            groundEdge = CreateShape("Bird Ground Outside View", chevron, edgeInk).transform;
            groundEdge.gameObject.SetActive(false);
            Hide();
        }

        public static bool HasAim(StrikeGuideDto guide) =>
            guide != null && SnapshotProtocol.IsVector3(guide.aim_m) &&
            guide.visual_radius_m > 0f && guide.visual_radius_m <= .4f &&
            float.IsFinite(guide.aim_m[0]) && float.IsFinite(guide.aim_m[1]) &&
            float.IsFinite(guide.aim_m[2]) && guide.aim_m[2] > 0f;

        public void Apply(StrikeGuideDto guide, Transform poseCamera, Vector3 bird, float radius, float now,
            Camera viewer)
        {
            if (!HasAim(guide) || poseCamera == null)
            {
                Hide();
                return;
            }
            root.gameObject.SetActive(true);
            var direction = Vector3.ProjectOnPlane(poseCamera.forward, Vector3.up).normalized;
            if (direction.sqrMagnitude < .01f) direction = Vector3.forward;
            ring.SetPositionAndRotation(SnapshotProtocol.ToWorld(guide.aim_m, poseCamera),
                Quaternion.LookRotation(direction, Vector3.up));
            ring.localScale = Vector3.one * guide.visual_radius_m;
            ring.gameObject.SetActive(guide.phase != "passed");
            shadow.position = new Vector3(bird.x, groundHeight + .012f, bird.z);
            float shadowRadius = Mathf.Max(.135f, radius * 2.5f);
            shadow.localScale = new Vector3(shadowRadius, shadowRadius * .82f, 1f);
            PlaceGroundEdge(viewer, bird);

            if (lastTarget != guide.target_id || lastPhase != guide.phase)
            {
                lastTarget = guide.target_id;
                lastPhase = guide.phase;
                phaseAt = now;
            }
            ringFilter.sharedMesh = guide.phase == "ready" ? solid : dashed;
            float pulse = Mathf.Clamp01(1f - (now - phaseAt) / .19f);
            Color tint = guide.phase == "ready" ? ReadyInk :
                guide.phase == "prepare" ? Color.Lerp(PrepareInk * .75f, PrepareInk, pulse) : PreviewInk;
            ringInk.SetColor("_BaseColor", tint);
        }

        public void Hide() => root.gameObject.SetActive(false);

        private void PlaceGroundEdge(Camera viewer, Vector3 bird)
        {
            if (viewer == null)
            {
                groundEdge.gameObject.SetActive(false);
                return;
            }
            Vector3 projection = viewer.WorldToViewportPoint(shadow.position);
            Vector3 target = viewer.WorldToViewportPoint(bird);
            // Keep the true floor point as-is. The small chevron is a view-edge cue.
            bool clipped = projection.z <= viewer.nearClipPlane || projection.y < GroundEdgeY;
            bool targetVisible = target.z > viewer.nearClipPlane && target.x > 0f && target.x < 1f &&
                target.y > 0f && target.y < 1f;
            groundEdge.gameObject.SetActive(clipped && targetVisible);
            if (!clipped || !targetVisible) return;
            float x = Mathf.Clamp(projection.z > viewer.nearClipPlane ? projection.x : target.x, .045f, .955f);
            Vector3 at = viewer.ViewportToWorldPoint(new Vector3(x, GroundEdgeY, target.z));
            Vector3 above = viewer.ViewportToWorldPoint(new Vector3(x, GroundEdgeY + .025f, target.z));
            groundEdge.SetPositionAndRotation(at, viewer.transform.rotation);
            groundEdge.localScale = Vector3.one * Vector3.Distance(at, above);
        }

        private MeshFilter CreateShape(string name, Mesh shape, Material ink)
        {
            var item = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer));
            item.transform.SetParent(root, false);
            var renderer = item.GetComponent<MeshRenderer>();
            renderer.sharedMaterial = ink;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            var filter = item.GetComponent<MeshFilter>();
            filter.sharedMesh = shape;
            return filter;
        }

        private static Material MakeMaterial(string name)
        {
            var ink = new Material(Shader.Find("Universal Render Pipeline/Unlit")) { name = name };
            ink.SetFloat("_Surface", 1f);
            ink.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
            ink.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
            ink.SetFloat("_ZWrite", 0f);
            ink.SetFloat("_Cull", (float)CullMode.Off);
            ink.SetOverrideTag("RenderType", "Transparent");
            ink.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            ink.renderQueue = (int)RenderQueue.Transparent;
            return ink;
        }

        private static Mesh BuildShape(string name, float inner, bool broken)
        {
            const int segments = 48;
            var vertices = new Vector3[segments * 2];
            var uv = new Vector2[vertices.Length];
            var triangles = new List<int>(segments * 6);
            for (int i = 0; i < segments; i++)
            {
                float angle = i * Mathf.PI * 2f / segments;
                Vector3 point = new Vector3(Mathf.Cos(angle), Mathf.Sin(angle));
                int a = i * 2, b = ((i + 1) % segments) * 2;
                vertices[a] = point;
                vertices[a + 1] = point * inner;
                uv[a] = new Vector2(point.x, point.y) * .5f + Vector2.one * .5f;
                uv[a + 1] = new Vector2(point.x, point.y) * (.5f * inner) + Vector2.one * .5f;
                if (broken && i % 6 >= 4) continue;
                triangles.Add(a); triangles.Add(b); triangles.Add(a + 1);
                if (inner == 0f) continue;
                triangles.Add(b); triangles.Add(b + 1); triangles.Add(a + 1);
            }
            var mesh = new Mesh { name = name, vertices = vertices, uv = uv, triangles = triangles.ToArray() };
            mesh.RecalculateBounds();
            return mesh;
        }

        private static Texture2D BuildShadowFalloff()
        {
            const int size = 32;
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, false)
                { name = "Soft ground shadow", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear };
            var pixels = new Color[size * size];
            for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                float distance = new Vector2((x + .5f) * 2f / size - 1f, (y + .5f) * 2f / size - 1f).magnitude;
                float alpha = 1f - Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(.30f, .96f, distance));
                pixels[y * size + x] = new Color(1f, 1f, 1f, alpha);
            }
            texture.SetPixels(pixels);
            texture.Apply(false, true);
            return texture;
        }

        private static Mesh BuildGroundEdge()
        {
            var mesh = new Mesh { name = "Ground cut-off chevron" };
            mesh.vertices = new[] { new Vector3(-.62f, .38f), new Vector3(0f, -.04f), new Vector3(.62f, .38f),
                new Vector3(-.62f, .14f), new Vector3(0f, -.28f), new Vector3(.62f, .14f) };
            mesh.triangles = new[] { 0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4 };
            mesh.RecalculateBounds();
            return mesh;
        }

        public void Dispose()
        {
            foreach (Object item in new Object[] { root.gameObject, dashed, solid, disk, chevron,
                ringInk, shadowInk, edgeInk, shadowFalloff })
            {
                if (Application.isPlaying) Object.Destroy(item);
                else Object.DestroyImmediate(item);
            }
        }
    }
}
