{{- define "experiential-recipes.v1.name" -}}
{{- printf "%s-recipes" .Release.Name | trunc 50 | trimSuffix "-" -}}
{{- end -}}

{{- define "experiential-recipes.v1.install" -}}
name: install-recipes
image: {{ if .Values.recipeImageDigest }}{{ printf "%s@%s" .Values.recipeImage .Values.recipeImageDigest | quote }}{{ else }}{{ printf "%s:%s" .Values.recipeImage .Chart.AppVersion | quote }}{{ end }}
securityContext:
  allowPrivilegeEscalation: false
  readOnlyRootFilesystem: true
volumeMounts:
  - {name: recipe-code, mountPath: /opt/recipes}
{{- end -}}

{{- define "experiential-recipes.v1.trainer" -}}
name: trainer
image: {{ .Values.runtimeImage | quote }}
command: ["python3", "-m", "exp.optimize.model.rl.run"]
args:
  - --config
  - /etc/recipes/config.json
  - --launch
  {{- with .Values.expectedConfigSha256 }}
  - --expect-config-sha256
  - {{ . | quote }}
  {{- end }}
  {{- if eq (.Values.config.recipe | default "sdpo") "claas" }}
  - --resume-if-exists
  {{- else if .Values.resume }}
  - --resume
  {{- end }}
  {{- if .Values.downloadModel }}
  - --download-model
  {{- end }}
env:
  - {name: PYTHONPATH, value: "/opt/recipes:/root/miles:/root/Megatron-LM"}
  - {name: HF_HOME, value: /data/hf}
  - name: EXP_MACHINE_ID
    valueFrom: {fieldRef: {fieldPath: spec.nodeName}}
  {{- with .Values.modelTokenSecret }}
  - name: HF_TOKEN
    valueFrom: {secretKeyRef: {name: {{ . | quote }}, key: token}}
  {{- end }}
resources:
  {{- $resources := deepCopy (.Values.trainerResources | default dict) }}
  {{- range $key := list "requests" "limits" }}
  {{- $items := get $resources $key | default dict }}
  {{- $_ := set $items "nvidia.com/gpu" 2 }}
  {{- $_ = set $resources $key $items }}
  {{- end }}
  {{- toYaml $resources | nindent 2 }}
volumeMounts:
  - {name: recipe-code, mountPath: /opt/recipes, readOnly: true}
  - {name: recipe-config, mountPath: /etc/recipes, readOnly: true}
  {{- if eq (.Values.config.recipe | default "sdpo") "claas" }}
  - {name: recipe-auth, mountPath: /etc/recipe-auth, readOnly: true}
  {{- end }}
  - {name: recipe-data, mountPath: /data}
  - {name: recipe-shm, mountPath: /dev/shm}
{{- end -}}

{{- define "experiential-recipes.v1.volumes" -}}
- name: recipe-code
  emptyDir: {}
- name: recipe-config
  configMap: {name: {{ include "experiential-recipes.v1.name" . }}-config}
- name: recipe-data
  persistentVolumeClaim: {claimName: {{ required "Set dataClaim to a persistent volume claim" .Values.dataClaim | quote }}}
{{- if eq (.Values.config.recipe | default "sdpo") "claas" }}
- name: recipe-auth
  secret: {secretName: {{ required "Set authSecret to a Secret with a token key for CLaaS" .Values.authSecret | quote }}}
{{- end }}
- name: recipe-shm
  emptyDir: {medium: Memory, sizeLimit: {{ .Values.sharedMemory | quote }}}
{{- end -}}
