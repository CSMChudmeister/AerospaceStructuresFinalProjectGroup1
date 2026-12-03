# One-time repo setup with the GitHub CLI (https://cli.github.com, run `gh auth login` first).
# Usage: powershell -File scripts/setup_github.ps1 -Repo OWNER/AerospaceStructuresFinalProjectGroup1 `
#          -Kaden user1 -Xander user2 -Brian user3 -Shanko user4
param([Parameter(Mandatory)][string]$Repo,
      [Parameter(Mandatory)][string]$Kaden, [Parameter(Mandatory)][string]$Xander,
      [Parameter(Mandatory)][string]$Brian,  [Parameter(Mandatory)][string]$Shanko)

# --- labels
$labels = @{ "task"="0E8A16"; "contract-change"="B60205"; "mesh-io"="1D76DB"; "materials"="1D76DB";
             "conditions"="5319E7"; "solver"="D93F0B"; "post"="5319E7"; "viz"="FBCA04"; "gui"="FBCA04";
             "integration"="0052CC"; "stretch"="C2E0C6" }
foreach ($k in $labels.Keys) { gh label create $k --color $labels[$k] --repo $Repo --force | Out-Null }

# --- milestones
$ms = @("M0 Contract freeze","M1 Modules v1","M2 Integration","M3 GUI + viz wired","M4 Verification and report")
foreach ($m in $ms) { gh api "repos/$Repo/milestones" -f title="$m" | Out-Null }

# --- issues: owner, id, title, label, milestone
$who = @{ K=$Kaden; X=$Xander; B=$Brian; S=$Shanko }
$issues = @(
 @("K","K1","Merge scaffold and freeze core contract","integration","M0 Contract freeze"),
 @("K","K2","load_mesh: meshio read, tets only, unit_scale, orientation fix","mesh-io","M1 Modules v1"),
 @("K","K3","segment_surface -> surface_groups (feature-angle)","mesh-io","M1 Modules v1"),
 @("K","K4","load_stl_surface + mesh_quality_report","mesh-io","M1 Modules v1"),
 @("K","K5","Materials DB >= 40 verified rows + custom materials","materials","M1 Modules v1"),
 @("K","K6","Sample meshes + tested docs/MESHING.md","mesh-io","M1 Modules v1"),
 @("K","K7","Integration: remove xfail, finish run_cantilever.py, tag v0.1","integration","M2 Integration"),
 @("K","K8","Wire real loaders/pipeline into GUI; review GUI PRs","integration","M3 GUI + viz wired"),
 @("X","X1","Vectorised tet4 element stiffness","solver","M1 Modules v1"),
 @("X","X2","Sparse global assembly (COO->CSR)","solver","M1 Modules v1"),
 @("X","X3","Dirichlet BCs + direct solve + patch test","solver","M1 Modules v1"),
 @("X","X4","Reactions, equilibrium check, singular-system error","solver","M1 Modules v1"),
 @("X","X5","CG/preconditioner + 50k element benchmark","solver","M2 Integration"),
 @("X","X6","Cantilever convergence study vs beam theory","solver","M4 Verification and report"),
 @("X","X7","STRETCH: tet10 element (needs contract-change issue)","stretch","M4 Verification and report"),
 @("B","B1","Selection helpers: plane, box, group","conditions","M1 Modules v1"),
 @("B","B2","Supports -> fixed DOFs/values (rollers, prescribed)","conditions","M1 Modules v1"),
 @("B","B3","Consistent nodal loads: force and pressure","conditions","M1 Modules v1"),
 @("B","B4","Gravity body force","conditions","M1 Modules v1"),
 @("B","B5","Element strain/stress recovery + von Mises","post","M1 Modules v1"),
 @("B","B6","Nodal averaging, principal stresses, safety factor","post","M1 Modules v1"),
 @("B","B7","Verification report: bar, cantilever, plate with hole","post","M4 Verification and report"),
 @("S","S1","viz: build_grid + show_results contour (fake results)","viz","M1 Modules v1"),
 @("S","S2","GUI shell: open mesh, material combo, QtInteractor (mocked)","gui","M1 Modules v1"),
 @("S","S3","Face picking via surface_groups -> Selection","gui","M3 GUI + viz wired"),
 @("S","S4","Supports/loads panels + glyphs","gui","M3 GUI + viz wired"),
 @("S","S5","Run in QThread, errors, busy state","gui","M3 GUI + viz wired"),
 @("S","S6","Results panel: field dropdown, deform slider, legend, probe","gui","M3 GUI + viz wired"),
 @("S","S7","Offscreen GUI smoke test + README screenshots","gui","M4 Verification and report")
)
foreach ($i in $issues) {
  $body = "Task **$($i[1])** in tasks/todo.md. Spec: spec/SPEC-*.md for this module. Definition of Done: docs/GIT_WORKFLOW.md."
  gh issue create --repo $Repo --title "$($i[1]): $($i[2])" --body $body `
     --label "task,$($i[3])" --milestone $i[4] --assignee $who[$i[0]] | Out-Null
}

# --- branch protection (public repos or paid plans only; fails harmlessly otherwise)
$protect = @'
{ "required_status_checks": { "strict": true, "contexts": [] },
  "enforce_admins": false,
  "required_pull_request_reviews": { "required_approving_review_count": 1, "require_code_owner_reviews": false },
  "restrictions": null }
'@
try { $protect | gh api -X PUT "repos/$Repo/branches/main/protection" --input - | Out-Null }
catch { Write-Warning "Branch protection not applied (private repo on free plan?). Set it manually in Settings > Branches." }
Write-Host "GitHub setup done."
