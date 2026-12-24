module tiangong.local/gpustack/prefix-shadow

go 1.24.4

require (
	github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb v0.0.0
	github.com/higress-group/proxy-wasm-go-sdk v0.0.0-20251103120604-77e9cce339d2
	github.com/tidwall/gjson v1.18.0
)

require (
	github.com/tidwall/match v1.1.1 // indirect
	github.com/tidwall/pretty v1.2.1 // indirect
)

// The v0.5.1.post2 release uses a plural module name in a singular Git repository.
replace github.com/gpustack/gpustack-higress-plugins/extensions/gpustack-lb => github.com/gpustack/gpustack-higress-plugin/extensions/gpustack-lb v0.0.0-20261110070750-7399bd9bc341
