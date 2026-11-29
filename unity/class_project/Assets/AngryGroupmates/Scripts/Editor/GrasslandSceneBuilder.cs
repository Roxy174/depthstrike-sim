using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

namespace AngryGroupmates.EditorTools
{
    /// <summary>
    /// Builds the first playable-looking grassland preview for P1: sky gradient,
    /// tiled grass, clouds, slingshot, fences, eggs, sun and the assembled pig
    /// hero. The layout follows the art design values in depthstrike-art/docs.
    /// The scene is a pure Unity render target; Python still owns all gameplay
    /// judgement, so nothing here uses colliders or physics.
    /// </summary>
    public static class GrasslandSceneBuilder
    {
        private const string Root = "Assets/AngryGroupmates";
        private const string PrefabRoot = Root + "/Prefabs";
        private const string MaterialRoot = Root + "/Materials";
        private const string TextureRoot = Root + "/Textures";
        private const string ScenePath = Root + "/Scenes/Grassland.unity";

        // The runtime capture component checks this SessionState flag after the
        // editor enters Play mode, then writes one PNG and exits again. Public so
        // the P2 preview menu can reuse the same one-shot capture mechanism.
        public const string CaptureFlag = "AngryGroupmates.CaptureGallery";

        /// <summary>
        /// P1 entry point. Rebuilds the hero prefab, builds the grassland scene,
        /// saves it, and starts Play mode so GalleryCapture can write the preview.
        /// </summary>
        [MenuItem("Tools/Angry Groupmates/P1 - Build Grassland Scene", priority = 1)]
        public static void BuildP1()
        {
            Debug.Log("[AngryGroupmates] P1 build started.");

            // Entering Play mode while already playing would double-build the scene.
            if (EditorApplication.isPlayingOrWillChangePlaymode)
            {
                Debug.LogWarning("[AngryGroupmates] Exit Play mode before building the grassland scene.");
                return;
            }

            // Never discard the user's open edits silently. Cancelling this prompt
            // aborts the whole build, so log it instead of failing silently.
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
            {
                Debug.LogWarning("[AngryGroupmates] P1 build cancelled at the save-scene prompt.");
                return;
            }

            RebuildScene();

            // Arm the one-shot screenshot and enter Play mode.
            SessionState.SetBool(CaptureFlag, true);
            Debug.Log("[AngryGroupmates] P1 build complete; entering Play mode for the preview capture.");
            EditorApplication.EnterPlaymode();
        }

        /// <summary>
        /// Rebuilds every prefab and the Grassland scene without entering Play
        /// mode. P1 and the P2 pose preview both use this so the sky fix and prop
        /// layout stay in one place.
        /// </summary>
        public static void RebuildScene()
        {
            AssetDatabase.Refresh();

            // The gallery build already created every prop prefab; rerun the
            // material fixer as a safety net and rebuild the hero composition.
            ArtMaterialFixer.FixAll();
            ArtPrefabBuilder.BuildAll();
            CharacterAssembler.BuildAll();

            BuildScene();
            AssetDatabase.SaveAssets();
        }

        /// <summary>
        /// Rebuilds the saved Grassland scene from scratch. Existing objects in
        /// that scene are discarded; the file itself is overwritten.
        /// </summary>
        private static void BuildScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // One root keeps the hierarchy readable in the editor.
            GameObject root = new GameObject("Grassland");

            // ---------- Camera ----------
            // Third-person view from behind the player, looking down the lane
            // toward the slingshot and the bird spawn area.
            GameObject cameraObject = new GameObject("Main Camera");
            cameraObject.transform.SetParent(root.transform);
            cameraObject.tag = "MainCamera";
            Camera camera = cameraObject.AddComponent<Camera>();
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.3725f, 0.6902f, 0.9176f); // #5FB0EA sky blue
            camera.fieldOfView = 60f;
            camera.nearClipPlane = 0.1f;
            camera.farClipPlane = 200f;
            // Closer than the original 3.2 m so the pig fills about two thirds of
            // the screen height, and tilted onto the chest so the bird fly-by
            // band (1.0-1.4 m) sits around the centre of the frame.
            cameraObject.transform.position = new Vector3(0f, 1.45f, -2.2f);
            cameraObject.transform.LookAt(new Vector3(0f, 1.2f, 0f));

            // ---------- Pose camera reference ----------
            // Represents the physical RGB-D camera in front of the player. The
            // Python snapshot is in that camera's OpenCV space (X right, Y down,
            // Z forward); this transform (180 Y yaw) maps it back into the scene.
            // It has no Camera component and never renders.
            GameObject poseCamera = new GameObject("Pose Camera");
            poseCamera.transform.SetParent(root.transform);
            poseCamera.transform.position = new Vector3(0f, 1.2f, 2.5f);
            poseCamera.transform.rotation = Quaternion.Euler(0f, 180f, 0f);

            // ---------- Ground ----------
            // 40x40 m plane centered 10 m ahead, grass texture tiled 20x.
            GameObject ground = GameObject.CreatePrimitive(PrimitiveType.Plane);
            ground.name = "Grass Ground";
            ground.transform.SetParent(root.transform);
            ground.transform.position = new Vector3(0f, 0f, 10f);
            ground.transform.localScale = new Vector3(4f, 1f, 4f);
            ground.GetComponent<Renderer>().sharedMaterial = CreateGrassMaterial();
            // Rendering only; gameplay is judged in Python.
            Object.DestroyImmediate(ground.GetComponent<Collider>());

            // ---------- Sky ----------
            // A large vertical gradient quad behind the far ground edge. The
            // camera background fills any gap above the quad.
            GameObject sky = GameObject.CreatePrimitive(PrimitiveType.Quad);
            sky.name = "Sky Gradient";
            sky.transform.SetParent(root.transform);
            sky.transform.position = new Vector3(0f, 10f, 30f);
            // The quad must be wider than the 60-degree horizontal frustum at
            // z=30 (about 68 m), otherwise the camera background shows as two
            // vertical strips at the left and right screen edges.
            sky.transform.localScale = new Vector3(120f, 20f, 1f);
            sky.GetComponent<Renderer>().sharedMaterial = CreateUnlitMaterial("SkyGradient", TextureRoot + "/Env/sky_gradient.png", false);
            sky.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;
            Object.DestroyImmediate(sky.GetComponent<Collider>());

            // ---------- Clouds ----------
            // Flat billboards far enough away that moving the camera does not
            // break the parallax illusion.
            AddCloud(root.transform, "Cloud A", TextureRoot + "/Env/cloud_01.png", new Vector3(-12f, 8f, 25f), new Vector2(9f, 4.5f));
            AddCloud(root.transform, "Cloud B", TextureRoot + "/Env/cloud_02.png", new Vector3(0f, 9.2f, 26f), new Vector2(11f, 5.5f));
            AddCloud(root.transform, "Cloud C", TextureRoot + "/Env/cloud_03.png", new Vector3(12f, 7f, 24f), new Vector2(8f, 4f));

            // ---------- Slingshot ----------
            // Off to the left of the lane instead of dead centre: the camera
            // sits behind the pig, so a slingshot at x=0 would be completely
            // hidden by the hero.  x=-5.9 / z=6.6 puts it at NDC x about
            // -0.65, outside both the T-pose arm silhouette (0.40) and the
            // egg cluster to its right.  Yaw 180 faces the pouch at the player.
            AddPrefab(root.transform, PrefabRoot + "/Props/Slingshot.prefab",
                new Vector3(-5.9f, 0f, 6.6f), Quaternion.Euler(0f, 180f, 0f));

            // ---------- Fences ----------
            // Scattered along both sides at different depths and angles rather
            // than one tight row.  The gaps keep them from merging into a
            // single horizon line, and the side offset keeps them out of the
            // hero's silhouette.  Small height jitter avoids a machined look.
            // The near-left panel sits at x=-8.2 because the 2.36 m fence is
            // wide enough to touch the slingshot at x=-5.9 otherwise.
            float[] fenceXs = { -8.2f, -8.8f, -11.5f, 6.0f, 8.6f, 11.2f };
            float[] fenceYs = { 0.012f, 0.024f, 0f, 0f, 0.020f, 0.008f };
            float[] fenceZs = { 7.4f, 10.2f, 13.8f, 7.6f, 11.2f, 14.6f };
            float[] fenceYaws = { 12f, -8f, 18f, -14f, 9f, -20f };
            for (int i = 0; i < fenceXs.Length; i++)
            {
                AddPrefab(root.transform, PrefabRoot + "/Props/Fence.prefab",
                    new Vector3(fenceXs[i], fenceYs[i], fenceZs[i]),
                    Quaternion.Euler(0f, fenceYaws[i], 0f));
            }

            // ---------- Eggs ----------
            // A row of three eggs beside the slingshot base.  The source egg
            // is 0.22 m tall, so scales 3.1-3.4 make them 0.68-0.75 m tall:
            // at least half of the 1.238 m slingshot, as requested.  Each egg
            // sits at a different depth, which spreads them into a diagonal
            // row in the NDC band between the slingshot and the pig's hand.
            AddPrefab(root.transform, PrefabRoot + "/Props/Egg.prefab",
                new Vector3(-4.25f, 0f, 7.0f), Quaternion.Euler(0f, 30f, 0f), 3.1f);
            AddPrefab(root.transform, PrefabRoot + "/Props/Egg.prefab",
                new Vector3(-5.15f, 0f, 7.5f), Quaternion.Euler(0f, 140f, 0f), 3.3f);
            AddPrefab(root.transform, PrefabRoot + "/Props/Egg.prefab",
                new Vector3(-6.1f, 0f, 8.0f), Quaternion.Euler(0f, 250f, 0f), 3.4f);

            // ---------- Sun ----------
            // Same warm key light as the gallery so colours stay consistent.
            GameObject lightObject = new GameObject("Sun");
            lightObject.transform.SetParent(root.transform);
            Light light = lightObject.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.2f;
            light.shadows = LightShadows.Soft;
            lightObject.transform.rotation = Quaternion.Euler(50f, -30f, 0f);

            // Trilight ambient: cool sky above, bright horizon, green bounce below.
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.6588f, 0.8627f, 0.9647f);    // #A8DCF6
            RenderSettings.ambientEquatorColor = new Color(0.9020f, 0.9686f, 1.0f);   // #E6F7FF
            RenderSettings.ambientGroundColor = new Color(0.4196f, 0.5608f, 0.2275f); // #6B8F3A

            // ---------- Player ----------
            // Origin, facing +Z down the lane toward the slingshot.
            AddPrefab(root.transform, CharacterAssembler.PrefabPath, Vector3.zero, Quaternion.identity);

            // ---------- Preview capture ----------
            GameObject captureObject = new GameObject("SceneCapture");
            captureObject.transform.SetParent(root.transform);
            GalleryCapture capture = captureObject.AddComponent<GalleryCapture>();
            capture.captureFileName = "grassland.png";

            EnsureFolder(Root + "/Scenes");
            EditorSceneManager.SaveScene(scene, ScenePath);
            // Reopen from disk so the saved scene is the one that plays.
            EditorSceneManager.OpenScene(ScenePath);
            Debug.Log($"[AngryGroupmates] Grassland scene saved: {ScenePath}");
        }

        /// <summary>Adds one cloud billboard with a transparent unlit material.</summary>
        private static void AddCloud(Transform parent, string name, string texturePath, Vector3 position, Vector2 size)
        {
            GameObject cloud = GameObject.CreatePrimitive(PrimitiveType.Quad);
            cloud.name = name;
            cloud.transform.SetParent(parent);
            cloud.transform.position = position;
            cloud.transform.localScale = new Vector3(size.x, size.y, 1f);
            Renderer renderer = cloud.GetComponent<Renderer>();
            renderer.sharedMaterial = CreateUnlitMaterial("Cloud_" + name.Replace(" ", ""), texturePath, true);
            renderer.shadowCastingMode = ShadowCastingMode.Off;
            renderer.receiveShadows = false;
            Object.DestroyImmediate(cloud.GetComponent<Collider>());
        }

        /// <summary>Instantiates a saved prefab under the scene root.</summary>
        private static void AddPrefab(Transform parent, string prefabPath, Vector3 position, Quaternion rotation, float scale = 1f)
        {
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (prefab == null)
            {
                Debug.LogError($"[AngryGroupmates] Prefab not found: {prefabPath}");
                return;
            }

            GameObject instance = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
            if (instance == null) return;
            instance.transform.SetParent(parent, false);
            instance.transform.position = position;
            instance.transform.rotation = rotation;
            instance.transform.localScale = Vector3.one * scale;
        }

        /// <summary>Creates or updates the tiled grass URP/Lit material.</summary>
        private static Material CreateGrassMaterial()
        {
            Material material = LoadOrCreateMaterial(MaterialRoot + "/GrassGround.mat");
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
            if (urpLit != null) material.shader = urpLit;

            material.SetColor("_BaseColor", Color.white);
            material.SetFloat("_Smoothness", 0.1f);
            material.SetFloat("_Metallic", 0f);

            Texture2D grass = AssetDatabase.LoadAssetAtPath<Texture2D>(TextureRoot + "/Env/grass_tile.png");
            if (grass != null)
            {
                material.SetTexture("_BaseMap", grass);
                // Floor tiles repeat every 2 m across the 40 m plane.
                material.SetTextureScale("_BaseMap", new Vector2(20f, 20f));
            }
            else
            {
                Debug.LogError($"[AngryGroupmates] Grass texture not found: {TextureRoot}/Env/grass_tile.png");
            }

            EditorUtility.SetDirty(material);
            return material;
        }

        /// <summary>
        /// Creates or updates an unlit material for the sky and cloud quads.
        /// Transparent materials use the standard URP alpha-blend setup.
        /// </summary>
        private static Material CreateUnlitMaterial(string name, string texturePath, bool transparent)
        {
            Material material = LoadOrCreateMaterial(MaterialRoot + "/" + name + ".mat");
            Shader urpUnlit = Shader.Find("Universal Render Pipeline/Unlit");
            if (urpUnlit != null) material.shader = urpUnlit;

            material.SetColor("_BaseColor", Color.white);
            // Two-sided so billboards stay visible whichever way they face.
            material.SetFloat("_Cull", 0f);

            Texture2D texture = AssetDatabase.LoadAssetAtPath<Texture2D>(texturePath);
            if (texture != null)
            {
                material.SetTexture("_BaseMap", texture);
            }
            else
            {
                Debug.LogError($"[AngryGroupmates] Texture not found: {texturePath}");
            }

            if (transparent)
            {
                // Standard URP Unlit transparent state: alpha blending, no depth
                // writes, drawn after opaque geometry.
                material.SetFloat("_Surface", 1f);
                material.SetFloat("_Blend", 0f);
                material.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
                material.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
                material.SetFloat("_ZWrite", 0f);
                material.SetFloat("_AlphaClip", 0f);
                material.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
                material.renderQueue = (int)RenderQueue.Transparent;
            }
            else
            {
                material.SetFloat("_Surface", 0f);
                material.SetFloat("_Blend", 0f);
                material.SetFloat("_SrcBlend", (float)BlendMode.One);
                material.SetFloat("_DstBlend", (float)BlendMode.Zero);
                material.SetFloat("_ZWrite", 1f);
                material.DisableKeyword("_SURFACE_TYPE_TRANSPARENT");
                material.renderQueue = (int)RenderQueue.Geometry;
            }

            EditorUtility.SetDirty(material);
            return material;
        }

        /// <summary>Loads an existing material asset or creates it at <paramref name="path"/>.</summary>
        private static Material LoadOrCreateMaterial(string path)
        {
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material != null) return material;

            EnsureFolder(System.IO.Path.GetDirectoryName(path)?.Replace('\\', '/'));
            material = new Material(Shader.Find("Universal Render Pipeline/Unlit"));
            AssetDatabase.CreateAsset(material, path);
            return material;
        }

        /// <summary>Recursively creates a folder in the asset database.</summary>
        private static void EnsureFolder(string path)
        {
            if (string.IsNullOrEmpty(path) || AssetDatabase.IsValidFolder(path)) return;
            string parent = System.IO.Path.GetDirectoryName(path)?.Replace('\\', '/');
            if (string.IsNullOrEmpty(parent)) return;
            EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, System.IO.Path.GetFileName(path));
        }
    }
}
