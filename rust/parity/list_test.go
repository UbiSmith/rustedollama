//go:build !windows

package parity

import (
	"crypto/sha256"
	"fmt"
	"math/rand/v2"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"

	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/server"
)

// TestList prints "ollama list" with both versions for many random model
// stores, most of which contain broken models too.
func TestList(t *testing.T) {
	rust := rustProgram(t)
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("HOME", t.TempDir())
	t.Setenv("OLLAMA_NO_CLOUD", "1")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	handler, err := new(server.Server).GenerateRoutes()
	if err != nil {
		t.Fatal(err)
	}
	api := httptest.NewServer(handler)
	defer api.Close()
	t.Setenv("OLLAMA_HOST", api.URL)

	r := newRand()
	rows, warnings, failures := 0, 0, 0
	for i := range 300 {
		models := filepath.Join(t.TempDir(), "models")
		randomStore(t, r, models)
		t.Setenv("OLLAMA_MODELS", models)
		args := []string{"list"}
		if i%5 == 0 {
			args = append(args, pick(r, "g", "GEMMA", "example.com/", "none"))
		}

		var stderr strings.Builder
		command := exec.Command(rust, args...)
		command.Stderr = &stderr
		got, err := command.Output()
		if err != nil {
			t.Fatalf("rust: %v\n%s", err, stderr.String())
		}
		command = exec.Command(self, args...)
		command.Env = append(os.Environ(), runAsOllama+"=1")
		command.Stderr = os.Stderr
		want, err := command.Output()
		if err != nil {
			t.Fatalf("go: %v", err)
		}

		if string(got) != string(want) {
			t.Errorf("store %d %v\ngo:\n%s\nrust:\n%s\n%s", i, args, want, got, stderr.String())
			if failures++; failures == 3 {
				t.Fatal("stopping after 3 differences")
			}
		}
		rows += strings.Count(string(want), "\n") - 1
		warnings += strings.Count(stderr.String(), "\n")
	}
	t.Logf("compared %d listed models; %d more were broken", rows, warnings)
	if rows < 300 || warnings < 300 {
		t.Error("the stores should have both good and broken models")
	}
}

// usually returns the normal value most of the time, and otherwise one of the
// unusual ones.
func usually(r *rand.Rand, normal string, unusual ...string) string {
	if r.IntN(8) > 0 {
		return normal
	}
	return pick(r, unusual...)
}

type testStore struct {
	t    *testing.T
	r    *rand.Rand
	root string
	// blobs holds the digests written so far.
	blobs []string
}

func randomStore(t *testing.T, r *rand.Rand, root string) {
	s := &testStore{t: t, r: r, root: root}
	if err := os.MkdirAll(filepath.Join(root, "blobs"), 0o755); err != nil {
		t.Fatal(err)
	}
	s.addInlineList()
	count := r.IntN(12)
	for i := range count {
		s.addModel(i)
	}
}

func (s *testStore) write(path, data string) {
	s.t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		s.t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(data), 0o644); err != nil {
		s.t.Fatal(err)
	}
}

func (s *testStore) blobPath(digest string) string {
	return filepath.Join(s.root, "blobs", "sha256-"+digest)
}

// blob stores data and returns its digest. Rarely, the blob is damaged or
// missing.
func (s *testStore) blob(data string) string {
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))
	s.blobs = append(s.blobs, digest)
	switch s.r.IntN(25) {
	case 0:
	case 1:
		s.write(s.blobPath(digest), data+" ")
	default:
		s.write(s.blobPath(digest), data)
	}
	return digest
}

// addInlineList adds a healthy model whose ID is the hash of JSON that Ollama
// writes itself, so it shows any difference in how the JSON is written.
func (s *testStore) addInlineList() {
	layers := pick(s.r, ``, `,"layers":null`, `,"layers":[]`,
		`,"layers":[{"size":5,"from":"a<b>&\u2028\u0007\"é\\"},{"name":"/tensor\n\t\b\f\r\u007f"}]`)
	path := filepath.Join(s.root, "manifests", "example.com", "inline", "list", "latest")
	s.write(path, fmt.Sprintf(`{"mediaType":%q,"manifests":[{"config":{"size":%d}%s,"runner":"llamacpp"}]}`,
		manifest.MediaTypeManifestList, s.r.IntN(1000), layers))
	when := time.Now().Add(-100 * 24 * time.Hour)
	if err := os.Chtimes(path, when, when); err != nil {
		s.t.Fatal(err)
	}
}

func (s *testStore) addModel(i int) {
	r := s.r
	data := s.manifest()
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(data)))

	host := pick(r, "registry.ollama.ai", "registry.ollama.ai", "ollama.com", "ollama.com", "Ollama.com",
		"example.com", "localhost:5000", "localhost%3A5000", "localhost%3a5000")
	namespace := usually(r, pick(r, "library", "library", "me"), "Library", "bad.namespace")
	name := usually(r, pick(r, "gemma", "tiny.q4", "llama_3"), "Gemma", "-bad", "0123456789abcdef")
	tag := usually(r, pick(r, "latest", "1b", "27b-it-q4_K_M"), ".manifest-123")
	if len(s.blobs) > 0 && r.IntN(8) == 0 {
		// A name that is also the start of a digest.
		host, namespace, tag = "ollama.com", "library", "latest"
		name = pick(r, s.blobs...)[:pick(r, 11, 12, 20, 64)]
	}
	if r.IntN(15) == 0 {
		// The name Ollama reserves to protect files from older versions.
		host, namespace, name, tag = "registry.ollama.ai", "library", "llamacpp", digest
	}
	tree := pick(r, "manifests", "manifests-v2")
	path := filepath.Join(s.root, tree, host, namespace, name, tag)
	if _, err := os.Lstat(path); err == nil {
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		s.t.Fatal(err)
	}

	link := func(target string) {
		relative, err := filepath.Rel(filepath.Dir(path), target)
		if err != nil {
			s.t.Fatal(err)
		}
		if err := os.Symlink(relative, path); err != nil {
			s.t.Fatal(err)
		}
	}
	switch r.IntN(24) {
	case 0:
		s.write(filepath.Join(path, "a-folder-not-a-file"), data)
	case 1:
		link(s.blobPath(strings.Repeat("0", 64))) // leads nowhere
	case 2:
		outside := filepath.Join(filepath.Dir(s.root), "sha256-"+digest)
		s.write(outside, data)
		link(outside)
	case 3, 4, 5, 6, 7, 8, 9, 10, 11, 12:
		link(s.blobPath(s.blob(data)))
	default:
		s.write(path, data)
	}

	// A different age for each, away from where the wording changes.
	age := time.Duration(i+1)*pick(r, time.Minute, time.Hour, 24*time.Hour, 40*24*time.Hour) + 20*time.Second
	when := unix.NsecToTimeval(time.Now().Add(-age).UnixNano())
	if err := unix.Lutimes(path, []unix.Timeval{when, when}); err != nil {
		s.t.Fatal(err)
	}
}

func (s *testStore) manifest() string {
	r := s.r
	if r.IntN(4) > 0 {
		return s.single(usually(r, pick(r, "", "ggml", "llamacpp"), " MLX ", "llama.cpp", "unknown"))
	}

	var children []string
	for range r.IntN(4) {
		runner := usually(r, pick(r, "ggml", "llamacpp", "mlx"), "GGML", "other", "")
		child := s.single(runner)
		if r.IntN(2) == 0 {
			mediaType := usually(r, manifest.MediaTypeManifest, "", "other")
			child = fmt.Sprintf(`{"mediaType":%q,"digest":"sha256:%s","runner":%q}`, mediaType, s.blob(child), runner)
		}
		children = append(children, child)
	}
	if r.IntN(20) == 0 {
		children = append(children, fmt.Sprintf(`{"mediaType":%q,"manifests":[]}`, manifest.MediaTypeManifestList))
	}
	return fmt.Sprintf(`{"schemaVersion":2,"mediaType":%q,"manifests":[%s]}`,
		manifest.MediaTypeManifestList, strings.Join(children, ","))
}

// single writes a manifest for one model. Many have an oddity that Go either
// accepts or rejects.
func (s *testStore) single(runner string) string {
	r := s.r
	config := usually(r,
		pick(r,
			`{"model_format":"gguf","model_family":"llama","model_type":"7B","file_type":"Q4_0"}`,
			`{"model_format":"safetensors","context_length":4096}`,
			`{"model_format":"gguf","remote_model":"big","remote_host":"https://ollama.com"}`),
		`{"Model_Format":"gguf","REMOTE_MODEL":"big"}`,
		`{"model_format":null,"model_families":[null,"a"],"extra":[1,2]} trailing`,
		`{"context_length":"4096"}`, `{"model_families":"llama"}`, `{"draft":{"config":5}}`,
		`{"generation_defaults":{"top_k":40}}`, `{"generation_defaults":[]}`, `null`, `[]`, ``,
	)
	size := usually(r, fmt.Sprint(r.Int64N(50_000_000_000)),
		"0", "5", "999", "1000", "12345678901234", "-3", "null",
		"1.5", "1e3", "9223372036854775807", "9223372036854775808", `"7"`)
	configLayer := fmt.Sprintf(`{"mediaType":"application/vnd.docker.container.image.v1+json","digest":"sha256:%s","size":%d}`,
		s.blob(config), len(config))
	layer := fmt.Sprintf(`{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:%064d","size":%s%s}`,
		r.IntN(9), size, pick(r, "", "", `,"from":"a<b>&\u2028\u0007\"é\\"`, `,"name":"/tensor\n\t\b\f"`))

	extra := ""
	if runner != "" {
		extra = fmt.Sprintf(`,"runner":%q`, runner)
	}
	extra += usually(r, "", `,"format":"gguf"`, `,"other":{"x":[]}`, `,"digest":"bad"`,
		fmt.Sprintf(`,"digest":"sha256-%s"`, strings.Repeat("A", 64)))
	normal := fmt.Sprintf(`{"schemaVersion":2,"mediaType":%q,"config":%s,"layers":[%s,%s]%s}`,
		manifest.MediaTypeManifest, configLayer, layer, layer, extra)
	return usually(r, normal,
		normal+"\n",
		normal+"}",
		normal[:len(normal)/2],
		"",
		"null",
		"[]",
		`{"config":`+configLayer+extra+`}`,
		`{"config":`+configLayer+`,"layers":null`+extra+`}`,
		`{"config":`+configLayer+`,"layers":[]`+extra+`}`,
		`{"CONFIG":`+configLayer+`,"Layers":[`+layer+`,null]`+extra+`}`,
		`{"config":{"digest":"sha256:short"}`+extra+`}`,
		`{"config":null,"layers":[`+layer+`]`+extra+`}`,
		`{"schemaVersion":"2"`+extra+`}`,
	)
}
