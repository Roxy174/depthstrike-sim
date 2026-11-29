using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

public static class BuildProductPlayer
{
    private const string Scene = "Assets/AngryGroupmates/Scenes/Grassland.unity";
    private const string CharacterSource = "Assets/AngryGroupmates/Models/Character/Body/X Bot.fbx";

    public static void Run()
    {
        string destination = Environment.GetEnvironmentVariable("DEPTHSTRIKE_PRODUCT_EXE");
        if (string.IsNullOrEmpty(destination) || !Path.IsPathRooted(destination))
            throw new InvalidOperationException("Set DEPTHSTRIKE_PRODUCT_EXE to the absolute destination.");
        if (!File.Exists(CharacterSource))
            throw new FileNotFoundException("Run Setup-Demo.ps1 with -CharacterFbx to install the original character model.", CharacterSource);

        Directory.CreateDirectory(Path.GetDirectoryName(destination));
        BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
        {
            scenes = new[] { Scene },
            locationPathName = destination,
            target = BuildTarget.StandaloneWindows64,
        });
        if (report.summary.result != BuildResult.Succeeded)
            throw new InvalidOperationException("Win64 build failed: " + report.summary.result);
        Debug.Log("DEPTHSTRIKE PRODUCT PLAYER BUILT " + destination);
    }
}
