set root [file normalize [file join [file dirname [info script]] ..]]
set configuration [file join $root build vivado_projects create_projects.tcl]
if {![file exists $configuration]} { error "Prepare inputs with python/vivado_project_catalog.py first" }
source $configuration
