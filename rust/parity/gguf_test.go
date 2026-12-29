//go:build !windows

package parity

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
)

// maxArray matches MAX_ARRAY in the Rust half.
const maxArray = 8

func TestGGUF(t *testing.T) {
	r := newRand()
	dir := t.TempDir()
	var inputs []string
	write := func(data []byte) {
		path := filepath.Join(dir, fmt.Sprintf("%d.gguf", len(inputs)))
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		inputs = append(inputs, path)
	}
	for range 400 {
		data := randomGGUF(r)
		write(data)
		for range 12 {
			write(damage(r, data))
		}
	}

	accepted := 0
	compare(t, "gguf", inputs, func(path string) any {
		answer := describeGGUF(path)
		if answer != "error" {
			accepted++
		}
		return answer
	})
	t.Logf("%d files, of which Go accepts %d", len(inputs), accepted)
	if accepted < 400 || accepted > len(inputs)-400 {
		t.Error("the files should be a mix of good and bad ones")
	}
}

func describeGGUF(path string) any {
	m, err := gguf.ReadFileMetadata(path, maxArray)
	if err != nil {
		return "error"
	}
	values := map[string]string{}
	for key, value := range m.Values() {
		values[hexString(key)] = describeValue(value)
	}
	tensors := [][]any{}
	for _, tensor := range m.TensorInfos() {
		tensors = append(tensors, []any{
			hexString(tensor.Name), tensor.Offset, tensor.Shape, uint32(tensor.Type), tensor.NumBytes(),
		})
	}
	return map[string]any{
		"values":         values,
		"tensors":        tensors,
		"parameters":     m.ParameterCount(),
		"architecture":   hexString(m.Architecture()),
		"file_type":      m.FileType().String(),
		"context_length": m.ContextLength(),
	}
}

func describeValue(value any) string {
	if _, ok := value.([]any); ok {
		return "omitted"
	}
	v := reflect.ValueOf(value)
	if v.Kind() != reflect.Slice {
		return v.Kind().String() + " " + describeScalar(v)
	}
	items := make([]string, v.Len())
	for i := range items {
		items[i] = describeScalar(v.Index(i))
	}
	return "[]" + v.Type().Elem().Kind().String() + " " + strings.Join(items, ",")
}

func describeScalar(v reflect.Value) string {
	switch v.Kind() {
	case reflect.Float32:
		return fmt.Sprint(math.Float32bits(v.Interface().(float32)))
	case reflect.Float64:
		return fmt.Sprint(math.Float64bits(v.Float()))
	case reflect.String:
		return hexString(v.String())
	default:
		return fmt.Sprint(v.Interface())
	}
}

type ggufWriter struct {
	r       *rand.Rand
	order   binary.AppendByteOrder
	version uint32
	data    []byte
}

func (w *ggufWriter) u32(n uint32) { w.data = w.order.AppendUint32(w.data, n) }
func (w *ggufWriter) u64(n uint64) { w.data = w.order.AppendUint64(w.data, n) }

func (w *ggufWriter) string(s string) {
	if w.version == 1 {
		s += "\x00"
	}
	w.u64(uint64(len(s)))
	w.data = append(w.data, s...)
}

func (w *ggufWriter) count(n int) {
	if w.version == 1 {
		w.u32(uint32(n))
	} else {
		w.u64(uint64(n))
	}
}

// scalar writes a random value of a GGUF type other than array.
func (w *ggufWriter) scalar(kind uint32) {
	switch kind {
	case 8:
		w.string(pick(w.r, "", "llama", "héllo", "\xff\xfe raw", strings.Repeat("long", 2000)))
	case 0, 1, 7:
		w.data = append(w.data, byte(w.r.Uint32()))
	case 2, 3:
		w.data = w.order.AppendUint16(w.data, uint16(w.r.Uint32()))
	case 4, 5, 6:
		w.u32(w.r.Uint32())
	default:
		w.u64(w.r.Uint64())
	}
}

func (w *ggufWriter) value(kind uint32) {
	w.u32(kind)
	if kind != 9 {
		w.scalar(kind)
		return
	}
	item := pick[uint32](w.r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12)
	n := pick(w.r, 0, 1, 7, 8, 9, 100, 5000)
	w.u32(item)
	w.u64(uint64(n))
	for range n {
		w.scalar(item)
	}
}

// randomGGUF writes a file that is valid, apart from now and then using a
// tensor type or alignment that Ollama does not support.
func randomGGUF(r *rand.Rand) []byte {
	w := &ggufWriter{r: r, order: binary.LittleEndian, version: pick[uint32](r, 1, 2, 3, 3, 3, 4)}
	magic := "GGUF"
	if r.IntN(4) == 0 {
		w.order, magic = binary.BigEndian, "FUGG"
	}
	w.data = append(w.data, magic...)
	w.u32(w.version)

	type entry struct {
		key   string
		write func()
	}
	integer := func(n uint64) func() {
		kind := pick[uint32](r, 4, 5, 10, 11)
		return func() {
			w.u32(kind)
			if kind < 10 {
				w.u32(uint32(n))
			} else {
				w.u64(n)
			}
		}
	}
	var entries []entry
	if r.IntN(8) > 0 {
		entries = append(entries, entry{"general.architecture", func() { w.u32(8); w.string("llama") }})
	}
	if r.IntN(2) == 0 {
		entries = append(entries, entry{"llama.context_length", integer(r.Uint64() >> 40)})
	}
	if r.IntN(2) == 0 {
		entries = append(entries, entry{"general.file_type", integer(uint64(r.IntN(45)))})
	}
	alignment := 32
	if r.IntN(3) == 0 {
		alignment = pick(r, 1, 7, 8, 64, 4096)
		entries = append(entries, entry{"general.alignment", integer(uint64(alignment))})
	}
	for i := range r.IntN(8) {
		kind := uint32(r.IntN(13))
		key := pick(r, "repeated", "general.alignment", "general.architecture", "general.file_type", "llama.context_length")
		if r.IntN(12) > 0 {
			key = fmt.Sprintf("llama.key%d", i)
		}
		entries = append(entries, entry{key, func() { w.value(kind) }})
	}
	r.Shuffle(len(entries), func(i, j int) { entries[i], entries[j] = entries[j], entries[i] })

	tensorCount := r.IntN(6)
	w.count(tensorCount)
	w.count(len(entries))
	for _, entry := range entries {
		w.string(entry.key)
		entry.write()
	}

	size := 0
	for i := range tensorCount {
		w.string(fmt.Sprintf("blk.%d.weight", i))
		tensor := gguf.TensorInfo{Type: gguf.TensorType(r.IntN(43))}
		if r.IntN(30) > 0 {
			for tensor.Type.String() == "unknown" || tensor.Type.NumBytes() == 0 {
				tensor.Type = gguf.TensorType(r.IntN(43))
			}
		}
		for dim := range r.IntN(4) {
			n := uint64(1 + r.IntN(4))
			if dim == 0 && r.IntN(30) > 0 {
				n *= 256
			}
			tensor.Shape = append(tensor.Shape, n)
		}
		if len(tensor.Shape) == 0 {
			tensor.Type = gguf.TensorTypeF32
		}
		w.u32(uint32(len(tensor.Shape)))
		for _, dim := range tensor.Shape {
			w.u64(dim)
		}
		w.u32(uint32(tensor.Type))
		w.u64(uint64(size))
		size += max(0, int(tensor.NumBytes()))
	}
	if tensorCount > 0 {
		padding := (alignment - len(w.data)%alignment) % alignment
		w.data = append(w.data, make([]byte, padding+size)...)
	}
	return w.data
}

// damage returns a copy that is cut short, has some bytes changed, or has an
// extreme number written over part of it. The front of the file is favored,
// because that is where the structure is.
func damage(r *rand.Rand, data []byte) []byte {
	data = append([]byte(nil), data...)
	front := min(len(data), pick(r, 40, 400, len(data)))
	switch r.IntN(4) {
	case 0:
		return data[:r.IntN(len(data))]
	case 1:
		return data[:len(data)-1-r.IntN(min(len(data), 40))]
	case 2:
		for range 1 + r.IntN(3) {
			data[r.IntN(front)] ^= 1 << r.IntN(8)
		}
	default:
		extreme := pick[uint64](r, 0, 1, 1<<31, 1<<32-1, 1<<32, 1<<62, 1<<63-1, 1<<63, 1<<64-1)
		at := r.IntN(front)
		copy(data[at:], binary.LittleEndian.AppendUint64(nil, extreme))
	}
	return data
}
