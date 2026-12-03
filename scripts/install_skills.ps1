# Installs Addy Osmani's agent-skills (https://github.com/addyosmani/agent-skills) for your role.
# Requires Node.js (npx).  Usage:  powershell -File scripts/install_skills.ps1 -Role Xander
param([Parameter(Mandatory)][ValidateSet("Kaden","Xander","Brian","Shanko")][string]$Role)

$team = @("using-agent-skills","spec-driven-development","planning-and-task-breakdown",
          "incremental-implementation","test-driven-development","git-workflow-and-versioning",
          "code-review-and-quality","api-and-interface-design","context-engineering",
          "documentation-and-adrs","debugging-and-error-recovery")
$extra = @{
  Kaden  = @("ci-cd-and-automation","source-driven-development","code-simplification")
  Xander = @("doubt-driven-development","performance-optimization","source-driven-development")
  Brian  = @("doubt-driven-development","source-driven-development","code-simplification")
  Shanko = @("frontend-ui-engineering","source-driven-development","code-simplification")
}
foreach ($s in ($team + $extra[$Role])) {
  Write-Host "Installing $s ..."
  npx skills add addyosmani/agent-skills --skill $s
}
