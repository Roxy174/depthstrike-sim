using System;
using UnityEditor;
using UnityEngine;

namespace AngryGroupmates.EditorTools
{
    /// <summary>
    /// Applies the import settings from docs/UNITY_IMPORT.md to every asset under
    /// Assets/AngryGroupmates. Keeping this in code means a reimport always produces
    /// the same scale, normals, material location and texture flags.
    /// </summary>
    public sealed class ArtImportPostprocessor : AssetPostprocessor
    {
        // Asset folders are relative to the Unity project root and always use
        // forward slashes, even on Windows.
        private const string Root = "Assets/AngryGroupmates";
        private const string ModelsRoot = Root + "/Models";
        private const string TexturesRoot = Root + "/Textures";

        /// <summary>
        /// Model import settings. OBJ files are authored in meters, so they keep
        /// scale 1. The Mixamo FBX is authored in centimeters, so it is scaled
        /// down to meters explicitly instead of relying on the importer default.
        /// </summary>
        private void OnPreprocessModel()
        {
            if (!assetPath.StartsWith(ModelsRoot, StringComparison.Ordinal)) return;
            if (!(assetImporter is ModelImporter importer)) return;

            // All art models are static props except the Mixamo body. No colliders
            // are generated: gameplay collision is decided by the Python side.
            importer.addCollider = false;
            importer.importAnimation = false;
            importer.importBlendShapes = false;
            importer.importVisibility = false;
            importer.importCameras = false;
            importer.importLights = false;
            importer.importNormals = ModelImporterNormals.Import;
            importer.importTangents = ModelImporterTangents.None;
            importer.generateSecondaryUV = false;
            importer.weldVertices = false;
            importer.meshCompression = ModelImporterMeshCompression.Off;
            // Unity 6 deprecated the single optimizeMesh flag; disable both
            // halves explicitly so the art meshes stay untouched.
            importer.optimizeMeshPolygons = false;
            importer.optimizeMeshVertices = false;

            // Materials live as separate .mat files so the URP conversion pass can
            // find them and the prefabs can share one material per color.
            importer.materialImportMode = ModelImporterMaterialImportMode.ImportStandard;
            importer.materialLocation = ModelImporterMaterialLocation.External;

            bool isMixamoBody = assetPath.EndsWith("/X Bot.fbx", StringComparison.OrdinalIgnoreCase);
            // The third-person fists need the original palm bone weights and triangle indices.
            importer.isReadable = isMixamoBody;
            if (isMixamoBody)
            {
                // Mixamo exports centimeters. Scale 0.01 gives the documented
                // 1.809 m body height; creating a Humanoid avatar here also makes
                // the bone names available to the runtime pose driver.
                importer.useFileScale = false;
                importer.globalScale = 0.01f;
                importer.animationType = ModelImporterAnimationType.Human;
                importer.avatarSetup = ModelImporterAvatarSetup.CreateFromThisModel;
            }
            else
            {
                // OBJ assets are already in meters and have no skeleton.
                importer.useFileScale = false;
                importer.globalScale = 1f;
                importer.animationType = ModelImporterAnimationType.None;
            }
        }

        /// <summary>
        /// Texture import settings for UI sprites, environment textures and FX
        /// textures. UI textures stay uncompressed and unmipped so the baked title
        /// and panels keep their crisp edges at 1080p.
        /// </summary>
        private void OnPreprocessTexture()
        {
            if (!assetPath.StartsWith(TexturesRoot, StringComparison.Ordinal)) return;
            if (!(assetImporter is TextureImporter importer)) return;

            importer.sRGBTexture = true;
            importer.npotScale = TextureImporterNPOTScale.None;
            importer.filterMode = FilterMode.Bilinear;
            importer.maxTextureSize = 2048;
            importer.textureCompression = TextureImporterCompression.Uncompressed;

            if (assetPath.Contains("/Textures/UI/"))
            {
                // UI art is loaded as Sprite so it can go straight into Image
                // components. The wood panel gets a 48 px 9-slice border.
                importer.textureType = TextureImporterType.Sprite;
                importer.spriteImportMode = SpriteImportMode.Single;
                importer.alphaIsTransparency = true;
                importer.mipmapEnabled = false;
                importer.wrapMode = TextureWrapMode.Clamp;
                if (assetPath.EndsWith("/panel_wood.png", StringComparison.OrdinalIgnoreCase))
                {
                    importer.spriteBorder = new Vector4(48f, 48f, 48f, 48f);
                }
                return;
            }

            // Environment and FX textures are sampled by materials and particles,
            // not by SpriteRenderer. The grass tile must repeat; everything else
            // clamps at the edge.
            importer.textureType = TextureImporterType.Default;
            importer.alphaIsTransparency = true;
            bool isGrass = assetPath.EndsWith("/grass_tile.png", StringComparison.OrdinalIgnoreCase);
            importer.mipmapEnabled = isGrass;
            importer.wrapMode = isGrass ? TextureWrapMode.Repeat : TextureWrapMode.Clamp;
        }

        /// <summary>
        /// Forces every model and texture through the preprocessors above. The
        /// gallery builder calls this before converting materials, so the first
        /// import and every later rebuild use identical settings.
        /// </summary>
        public static void ReimportAll()
        {
            string[] modelGuids = AssetDatabase.FindAssets("", new[] { ModelsRoot });
            foreach (string guid in modelGuids)
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                if (path.EndsWith(".obj", StringComparison.OrdinalIgnoreCase) ||
                    path.EndsWith(".fbx", StringComparison.OrdinalIgnoreCase))
                {
                    AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
                }
            }

            string[] textureGuids = AssetDatabase.FindAssets("", new[] { TexturesRoot });
            foreach (string guid in textureGuids)
            {
                string path = AssetDatabase.GUIDToAssetPath(guid);
                if (path.EndsWith(".png", StringComparison.OrdinalIgnoreCase))
                {
                    AssetDatabase.ImportAsset(path, ImportAssetOptions.ForceUpdate);
                }
            }
        }
    }
}
