//go:build !windows

// Package parity checks that the Rust port gives the same answers as the Go
// code it replaces. The Go code is the reference: nothing here states an
// expected value by hand.
//
// The tests need the Rust program, and are skipped without it:
//
//	cargo build --manifest-path rust/Cargo.toml
//	OLLAMA_RS_BIN=$PWD/rust/target/debug/ollama-rs go test ./rust/parity
package parity

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"os"
	"os/exec"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/cmd"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/types/model"
)

// runAsOllama makes the test program behave as the real Go "ollama" command,
// so the tests can compare printed output.
const runAsOllama = "OLLAMA_PARITY_RUN_AS_OLLAMA"

func TestMain(m *testing.M) {
	if os.Getenv(runAsOllama) != "" {
		if err := cmd.NewCLI().Execute(); err != nil {
			os.Exit(1)
		}
		os.Exit(0)
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(io.Discard, nil)))
	gin.SetMode(gin.ReleaseMode)
	gin.DefaultWriter = io.Discard
	os.Exit(m.Run())
}

func rustProgram(t *testing.T) string {
	t.Helper()
	path := os.Getenv("OLLAMA_RS_BIN")
	if path == "" {
		t.Skip("OLLAMA_RS_BIN is not set")
	}
	return path
}

func newRand() *rand.Rand {
	return rand.New(rand.NewPCG(1, 2))
}

func pick[T any](r *rand.Rand, options ...T) T {
	return options[r.IntN(len(options))]
}

// compare asks the Rust program about every input and checks each answer
// against the one from Go.
func compare(t *testing.T, topic string, inputs []string, goAnswer func(string) any) {
	t.Helper()

	var stdin bytes.Buffer
	encoder := json.NewEncoder(&stdin)
	for _, input := range inputs {
		if err := encoder.Encode(input); err != nil {
			t.Fatal(err)
		}
	}
	command := exec.Command(rustProgram(t), "parity", topic)
	command.Stdin = &stdin
	command.Stderr = os.Stderr
	stdout, err := command.Output()
	if err != nil {
		t.Fatal(err)
	}

	lines := strings.Split(strings.TrimSuffix(string(stdout), "\n"), "\n")
	if len(lines) != len(inputs) {
		t.Fatalf("got %d answers for %d inputs", len(lines), len(inputs))
	}
	failures := 0
	for i, input := range inputs {
		encoded, err := json.Marshal(goAnswer(input))
		if err != nil {
			t.Fatal(err)
		}
		if want, got := decode(t, encoded), decode(t, []byte(lines[i])); !reflect.DeepEqual(got, want) {
			t.Errorf("%s %q\n  go:   %s\n  rust: %s", topic, input, encoded, lines[i])
			if failures++; failures == 10 {
				t.Fatal("stopping after 10 differences")
			}
		}
	}
}

func decode(t *testing.T, data []byte) any {
	t.Helper()
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	var value any
	if err := decoder.Decode(&value); err != nil {
		t.Fatalf("%v: %s", err, data)
	}
	return value
}

func TestNames(t *testing.T) {
	r := newRand()
	pieces := []string{
		"a", "B", "7", "model", "library", "registry.ollama.ai", "Registry.Ollama.AI", "latest", "https",
		"/", "/", "/", ":", ":", "://", "//", ".", "..", "-", "_", "@", " ", "é", "!MISSING!",
		strings.Repeat("x", 79), strings.Repeat("y", 80), strings.Repeat("z", 350),
	}
	var inputs []string
	for range 50_000 {
		var b strings.Builder
		for range r.IntN(10) {
			b.WriteString(pick(r, pieces...))
		}
		inputs = append(inputs, b.String())
	}

	compare(t, "names", inputs, func(input string) any {
		bare, full := model.ParseNameBare(input), model.ParseName(input)
		return []any{
			bare.Host, bare.Namespace, bare.Model, bare.Tag, bare.ProtocolScheme,
			bare.IsValid(), bare.String(), full.IsValid(), full.String(), full.DisplayShortest(),
		}
	})
}

// numbers returns every small number, those next to a power of 10 or a time
// unit, and random ones of every size.
func numbers(r *rand.Rand, limit int64) []string {
	var inputs []string
	add := func(n int64) {
		if n <= limit {
			inputs = append(inputs, strconv.FormatInt(n, 10), strconv.FormatInt(-n, 10))
		}
	}
	for n := range int64(200) {
		add(n)
	}
	for _, unit := range []int64{1000, 60, 3600, 24 * 3600, 7 * 24 * 3600, 30 * 24 * 3600, 365 * 24 * 3600} {
		for n := unit; n <= limit/10; n *= 10 {
			for _, near := range []int64{n - 1, n, n + 1, 2*n - 1, 2 * n, 3*n/2 - 1, 3 * n / 2} {
				add(near)
			}
		}
	}
	for range 20_000 {
		add(r.Int64() >> r.IntN(63))
	}
	return inputs
}

func TestBytes(t *testing.T) {
	compare(t, "bytes", numbers(newRand(), 1<<62), func(input string) any {
		n, err := strconv.ParseInt(input, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		return format.HumanBytes(n)
	})
}

func TestAges(t *testing.T) {
	// Go cannot represent a time span over 292 years.
	const century = 100 * 365 * 24 * 3600
	compare(t, "ages", numbers(newRand(), century), func(input string) any {
		n, err := strconv.ParseInt(input, 10, 64)
		if err != nil {
			t.Fatal(err)
		}
		// Go reads the clock a moment later, which only matters for a time
		// in the future. Half a millisecond makes up for it.
		age := time.Duration(n) * time.Second
		if n < 0 {
			age -= 500 * time.Microsecond
		}
		return format.HumanTime(time.Now().Add(-age), "Never")
	})
}

func hexString(s string) string {
	return fmt.Sprintf("%x", s)
}
