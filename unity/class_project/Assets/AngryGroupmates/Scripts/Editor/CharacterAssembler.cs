using UnityEditor;
using UnityEngine;

namespace AngryGroupmates.EditorTools
{
    /// <summary>
    /// Assembles the pig hero prefab from the Mixamo body and the hand-authored
    /// parts: pig head on the neck, cape on the chest, gloves on the hands,
    /// boots on the feet. The skeleton is left in its imported T-pose; P2 drives
    /// the bones from the Python snapshot, so no canned animation is used here.
    /// </summary>
    public static class CharacterAssembler
    {
        private const string Root = "Assets/AngryGroupmates";
        private const string BodyPath = Root + "/Models/Character/Body/X Bot.fbx";
        private const string PartPrefabRoot = Root + "/Prefabs/Character";
        private const string MaterialRoot = Root + "/Materials/Character";

        // The grassland builder instantiates this prefab at the world origin.
        public const string PrefabPath = PartPrefabRoot + "/PigHero.prefab";

        /// <summary>
        /// Builds the complete hero prefab. Safe to rerun; the hero prefab, every
        /// part prefab and the generated materials are all refreshed in place.
        /// </summary>
        [MenuItem("Tools/Angry Groupmates/Rebuild Pig Hero Prefab", priority = 22)]
        public static void BuildAll()
        {
            // A regenerated OBJ brings new submeshes and new materials, so the
            // part prefabs must be rebuilt before they are attached here. Doing
            // both refresh steps first turns this one menu item into a complete
            // pipeline: URP material fix -> part prefabs -> hero prefab.
            ArtMaterialFixer.FixAll();
            ArtPrefabBuilder.BuildAll();

            EnsureFolder(MaterialRoot);
            EnsureFolder(PartPrefabRoot);

            Material suit = CreateOrUpdateMaterial("HeroSuit", new Color(0.10f, 0.28f, 0.72f));
            Material joints = CreateOrUpdateMaterial("HeroJoints", new Color(0.55f, 0.08f, 0.08f));

            GameObject bodyAsset = AssetDatabase.LoadAssetAtPath<GameObject>(BodyPath);
            if (bodyAsset == null)
            {
                Debug.LogError($"[AngryGroupmates] Body model not found: {BodyPath}");
                return;
            }

            // Instantiate a plain copy so the parts and the body can be saved as
            // one self-contained hero prefab.
            GameObject body = Object.Instantiate(bodyAsset);
            body.name = "X Bot Body";

            // P2 writes bone rotations directly; an enabled Animator would
            // overwrite them every frame.
            foreach (Animator animator in body.GetComponentsInChildren<Animator>(true))
            {
                animator.enabled = false;
            }

            // The X Bot ships with two grey/red materials. Map the main surface
            // to the hero blue suit and the joint pieces to deep red trim.
            foreach (Renderer renderer in body.GetComponentsInChildren<Renderer>(true))
            {
                Material[] source = renderer.sharedMaterials;
                Material[] recolored = new Material[source.Length];
                for (int i = 0; i < source.Length; i++)
                {
                    // Null slots and unknown materials fall back to the suit.
                    recolored[i] = (source[i] != null && source[i].name.Contains("Joints")) ? joints : suit;
                }
                renderer.sharedMaterials = recolored;
            }

            Transform neck = FindBone(body.transform, "mixamorig:Neck");
            Transform chest = FindBone(body.transform, "mixamorig:Spine1");
            Transform leftHand = FindBone(body.transform, "mixamorig:LeftHand");
            Transform rightHand = FindBone(body.transform, "mixamorig:RightHand");
            Transform leftFoot = FindBone(body.transform, "mixamorig:LeftFoot");
            Transform rightFoot = FindBone(body.transform, "mixamorig:RightFoot");
            Transform headBone = FindBone(body.transform, "mixamorig:Head");
            if (neck == null || chest == null || leftHand == null || rightHand == null ||
                leftFoot == null || rightFoot == null || headBone == null)
            {
                Debug.LogError("[AngryGroupmates] Required Mixamo bones are missing; check the X Bot import rig.");
                Object.DestroyImmediate(body);
                return;
            }

            // The X Bot skull reaches about 30 cm above the neck bone, while the
            // flattened pig head is only about 28 cm tall. Left alone, the blue
            // robot scalp would poke through the top of the pig head. Collapsing
            // the head bone hides the skull inside the pig head; the pose driver
            // only writes rotations, so this tiny scale is safe at runtime.
            headBone.localScale = new Vector3(0.02f, 0.02f, 0.02f);

            // The pig head is parented to the neck, not the head bone: its short
            // neck cylinder plugs into the body's neck and the skull sits right
            // on the collar, which is what makes the neck read as "almost none".
            AttachPrefab(PartPrefabRoot + "/PigHead.prefab", neck, "PigHead");

            // The cape's collar pivot sits at the neck root and follows the chest
            // rigidly. X Bot has no Spine2, so Spine1 (the humanoid Chest) is the
            // top spine bone.
            GameObject capeRoot = new GameObject("CapeRoot");
            capeRoot.transform.SetParent(chest, false);
            capeRoot.transform.localPosition = neck.localPosition;
            capeRoot.transform.localRotation = Quaternion.identity;
            capeRoot.transform.localScale = Vector3.one;
            AttachPrefab(PartPrefabRoot + "/Cape.prefab", capeRoot.transform, "Cape");

            // Mixamo hand bones point down the fingers, and the gloves are built
            // with +Y from wrist to knuckles, so identity is the first fit.
            AttachPrefab(PartPrefabRoot + "/GloveLeft.prefab", leftHand, "GloveLeft");
            AttachPrefab(PartPrefabRoot + "/GloveRight.prefab", rightHand, "GloveRight");

            // The boots are modeled +Y up and +Z toward the toe, but Mixamo foot
            // bones run along the foot. Clearing the world rotation (instead of
            // the local one) stands the boot upright in the T-pose; afterwards it
            // simply follows the foot bone like any other rigid child.
            AlignToWorld(AttachPrefab(PartPrefabRoot + "/Boot.prefab", leftFoot, "BootLeft"));
            AlignToWorld(AttachPrefab(PartPrefabRoot + "/Boot.prefab", rightFoot, "BootRight"));

            // Root at the feet; the body keeps its imported orientation and scale.
            GameObject heroRoot = new GameObject("PigHero");
            body.transform.SetParent(heroRoot.transform, false);
            body.transform.localPosition = Vector3.zero;

            // The pose driver is part of the character, not of a preview scene:
            // it finds the Mixamo bones at runtime and stays inert until a pose
            // source component is present.
            heroRoot.AddComponent<SkeletonPoseDriver>();

            PrefabUtility.SaveAsPrefabAsset(heroRoot, PrefabPath);
            Object.DestroyImmediate(heroRoot);
            AssetDatabase.SaveAssets();
            Debug.Log($"[AngryGroupmates] Hero prefab built: {PrefabPath}");
        }

        /// <summary>Finds a bone by its Mixamo name anywhere under the body root.</summary>
        private static Transform FindBone(Transform root, string boneName)
        {
            foreach (Transform candidate in root.GetComponentsInChildren<Transform>(true))
            {
                if (candidate.name == boneName) return candidate;
            }
            return null;
        }

        /// <summary>
        /// Instantiates a part prefab under a bone with a clean local transform.
        /// Returns the instance so callers can correct its world orientation
        /// afterwards (the boots need that; the rest are fine with identity).
        /// </summary>
        private static GameObject AttachPrefab(string prefabPath, Transform parent, string name)
        {
            GameObject prefab = AssetDatabase.LoadAssetAtPath<GameObject>(prefabPath);
            if (prefab == null)
            {
                Debug.LogError($"[AngryGroupmates] Part prefab not found: {prefabPath}");
                return null;
            }

            GameObject instance = PrefabUtility.InstantiatePrefab(prefab) as GameObject;
            if (instance == null) return null;
            instance.name = name;
            instance.transform.SetParent(parent, false);
            instance.transform.localPosition = Vector3.zero;
            instance.transform.localRotation = Quaternion.identity;
            instance.transform.localScale = Vector3.one;
            return instance;
        }

        /// <summary>
        /// Rotates a freshly attached part so it stands upright in world space.
        /// Used by the boots, whose mesh axes do not match the foot bone axes.
        /// </summary>
        private static void AlignToWorld(GameObject instance)
        {
            if (instance == null) return;
            instance.transform.rotation = Quaternion.identity;
        }

        /// <summary>Creates or updates one flat-colored URP/Lit character material.</summary>
        private static Material CreateOrUpdateMaterial(string name, Color color)
        {
            Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
            if (urpLit == null)
            {
                Debug.LogError("[AngryGroupmates] URP/Lit shader not found; cannot build the hero materials.");
                return null;
            }

            string path = MaterialRoot + "/" + name + ".mat";
            Material material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(urpLit);
                AssetDatabase.CreateAsset(material, path);
            }
            material.shader = urpLit;
            material.SetColor("_BaseColor", color);
            material.SetFloat("_Smoothness", 0.25f);
            material.SetFloat("_Metallic", 0f);
            EditorUtility.SetDirty(material);
            return material;
        }

        /// <summary>Recursively creates a folder in the asset database.</summary>
        private static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            string parent = System.IO.Path.GetDirectoryName(path)?.Replace('\\', '/');
            if (string.IsNullOrEmpty(parent)) return;
            EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, System.IO.Path.GetFileName(path));
        }
    }
}
