// Package x86 is the Intel stage of the generator: it reads the intrinsic list of Intel,
// finds the instructions of each intrinsic with a C compiler, writes the Go assembler
// macros, checks them against a reference assembler, and translates the pseudocode of
// each intrinsic to Go.
//
// No benchmark: a tool of the developers, not a part of the models.
package x86

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/thebagchi/jexp/nn/nanogpt_go/simd/gen/internal/core"
)

// Node is one element of an XML document: its name, its attributes, its child elements
// and its text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
type Node struct {
	name  string
	attrs map[string]string
	kids  []*Node
	text  strings.Builder
}

// ParseXML reads an XML document and gives its root element.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func ParseXML(r io.Reader) (*Node, error) {
	var (
		dec   = xml.NewDecoder(r)
		root  = NewNode("")
		stack = []*Node{root}
	)

	for {
		tok, err := dec.Token()
		if errors.Is(err, io.EOF) {
			break
		}

		if err != nil {
			return nil, fmt.Errorf("xml: %w", err)
		}

		top := stack[len(stack)-1]

		switch t := tok.(type) {
		case xml.StartElement:
			n := NewNode(t.Name.Local)
			for _, a := range t.Attr {
				n.attrs[a.Name.Local] = a.Value
			}

			top.kids = append(top.kids, n)
			stack = append(stack, n)
		case xml.EndElement:
			stack = stack[:len(stack)-1]
		case xml.CharData:
			top.text.Write(t)
		}
	}

	if len(root.kids) == 0 {
		return nil, core.ErrNoData
	}

	return root.kids[0], nil
}

// NewNode gives an element with the name and no attributes, children or text.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func NewNode(name string) *Node {
	return &Node{name: name, attrs: map[string]string{}, kids: nil, text: strings.Builder{}}
}

// Attr gives the value of the attribute, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n *Node) Attr(key string) string {
	return n.attrs[key]
}

// Kids gives the child elements with the name.
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n *Node) Kids(name string) []*Node {
	var out []*Node

	for _, k := range n.kids {
		if k.name == name {
			out = append(out, k)
		}
	}

	return out
}

// Kid gives the text of the first child element with the name, or "".
//
// Revisions:
//   - 2026-12-16 23:44: initial creation
func (n *Node) Kid(name string) string {
	for _, k := range n.kids {
		if k.name == name {
			return k.text.String()
		}
	}

	return ""
}
