package internal

// The special tokens of the vocabularies: the text file specials.txt, embedded in the
// package, gives the family, the role, the id and the text of each one. A special token is
// not a part of the text of a document: it marks the start or the end of a document, or a
// part of a chat.

import (
	_ "embed" // the text file of the special tokens
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// SpecialsText is the text file of the special tokens (specials.txt).
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
var (
	//go:embed specials.txt
	SpecialsText string
)

// ErrSpecials is the error for a line of a file of special tokens that is not correct.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
var (
	ErrSpecials = errors.New("bad special token")
)

// Family is a family of vocabularies with its own special tokens.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Family string

// The families of specials.txt: the vocabularies of our trainers (nanogpt_go), GPT-2
// (r50k_base of tiktoken), GPT-4 (cl100k_base), the vocabularies of the trainers of
// nanochat, Llama 3, and Qwen 2, 3 and 3.5.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: FamilyNanogptGo
const (
	FamilyNanogptGo Family = "nanogpt_go"
	FamilyGPT2      Family = "gpt2"
	FamilyGPT4      Family = "gpt4"
	FamilyNanochat  Family = "nanochat"
	FamilyLlama3    Family = "llama3"
	FamilyQwen      Family = "qwen"
)

// Role is the job of a special token.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Role string

// The roles of the special tokens. RoleDocStart comes before the first token of a
// document (BOS, Beginning Of Sequence) and RoleDocEnd after the last one (EOS, End Of
// Sequence); RolePad fills a row that is not full. The chat roles mark the parts of a
// conversation: the system message, a message of the user or of the assistant, a tool call
// (code that the assistant runs) and its output, the name of a role (header), and a message
// (start and end). The fill-in-the-middle roles mark the parts of a code completion.
// RoleOther is a special token that the code does not use (an added token of a
// tokenizer.json).
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: RolePad, RoleSystemStart, RoleSystemEnd
const (
	RoleDocStart       Role = "doc_start"
	RoleDocEnd         Role = "doc_end"
	RolePad            Role = "pad"
	RoleSystemStart    Role = "system_start"
	RoleSystemEnd      Role = "system_end"
	RoleUserStart      Role = "user_start"
	RoleUserEnd        Role = "user_end"
	RoleAssistantStart Role = "assistant_start"
	RoleAssistantEnd   Role = "assistant_end"
	RoleToolStart      Role = "tool_start"
	RoleToolEnd        Role = "tool_end"
	RoleOutputStart    Role = "output_start"
	RoleOutputEnd      Role = "output_end"
	RoleHeaderStart    Role = "header_start"
	RoleHeaderEnd      Role = "header_end"
	RoleMessageStart   Role = "message_start"
	RoleMessageEnd     Role = "message_end"
	RoleFimPrefix      Role = "fim_prefix"
	RoleFimMiddle      Role = "fim_middle"
	RoleFimSuffix      Role = "fim_suffix"
	RolePromptEnd      Role = "prompt_end"
	RoleOther          Role = "other"
)

// SpecialFields is the number of fields of a line of specials.txt; NoSpecialID is the id
// field of a token without a fixed id; SpecialComment starts a comment line.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
const (
	SpecialFields  = 4
	NoSpecialID    = "-"
	SpecialComment = "#"
)

// Special is a special token: its family, its role, its id (if the family has fixed ids)
// and its text. Only ParseSpecials makes one, thus each Special is a correct line.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
type Special struct {
	family Family
	role   Role
	id     int32
	fixed  bool
	text   string
}

// Family gives the family of s.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func (s Special) Family() Family {
	return s.family
}

// Role gives the role of s.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func (s Special) Role() Role {
	return s.role
}

// ID gives the token id of s, and false when the vocabulary file gives the id (no fixed id
// in specials.txt).
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func (s Special) ID() (int32, bool) {
	return s.id, s.fixed
}

// Text gives the text of s, for example "<|endoftext|>".
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func (s Special) Text() string {
	return s.text
}

// Specials gives all the special tokens of specials.txt, in the order of the file. Each call
// parses the file again (it is small), thus the caller can change the slice.
//
// Example:
//
//	for _, s := range tokenizer.Specials() {
//		fmt.Println(s.Family(), s.Role(), s.Text())
//	}
//
// Benchmark: BenchmarkSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func Specials() []Special {
	list, err := ParseSpecials(SpecialsText)
	if err != nil {
		panic(err) // TestSpecialsFile checks the file
	}

	return list
}

// FamilySpecials gives the special tokens of family f, in the order of specials.txt; none
// for a family that is not in the file.
//
// Example:
//
//	ids := map[int32]string{}
//	for _, s := range tokenizer.FamilySpecials(tokenizer.FamilyGPT4) {
//		if id, ok := s.ID(); ok {
//			ids[id] = s.Text()
//		}
//	}
//
// Benchmark: BenchmarkSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func FamilySpecials(f Family) []Special {
	return slices.DeleteFunc(Specials(), func(s Special) bool {
		return s.family != f
	})
}

// FindSpecial gives the special token of family f with role r, and false when the family has
// no such token.
//
// Example:
//
//	bos, ok := tokenizer.FindSpecial(tokenizer.FamilyNanochat, tokenizer.RoleDocStart)
//	if ok {
//		fmt.Println(bos.Text()) // <|bos|>
//	}
//
// Benchmark: BenchmarkSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func FindSpecial(f Family, r Role) (Special, bool) {
	for _, s := range Specials() {
		if s.family == f && s.role == r {
			return s, true
		}
	}

	return Special{family: "", role: "", id: 0, fixed: false, text: ""}, false
}

// ParseSpecials reads a file of special tokens in the format of specials.txt: empty lines and
// comment lines, and lines of 4 fields. It gives ErrSpecials for an unknown family or role, an
// id that is not "-" or a number from 0 to 2^31-1, an empty text, or a family with a role
// (other than RoleOther) or a text two times.
//
// Benchmark: BenchmarkSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func ParseSpecials(text string) ([]Special, error) {
	var list []Special

	for n, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, SpecialComment) {
			continue
		}

		s, err := ParseSpecialLine(line)
		if err == nil {
			err = CheckSpecial(list, s)
		}

		if err != nil {
			return nil, fmt.Errorf("line %d: %w", n+1, err)
		}

		list = append(list, s)
	}

	return list, nil
}

// ParseSpecialLine reads one line of 4 fields: family, role, id and text.
//
// No benchmark: one line of ParseSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func ParseSpecialLine(line string) (Special, error) {
	var (
		f = strings.Fields(line)
		s = Special{family: "", role: "", id: 0, fixed: false, text: ""}
	)

	if len(f) != SpecialFields {
		return s, fmt.Errorf("%w: %d fields, not %d: %q",
			ErrSpecials, len(f), SpecialFields, line)
	}

	s.family, s.role, s.text = Family(f[0]), Role(f[1]), f[3]

	if !slices.Contains(Families(), s.family) {
		return s, fmt.Errorf("%w: family %q", ErrSpecials, f[0])
	}

	if !slices.Contains(Roles(), s.role) {
		return s, fmt.Errorf("%w: role %q", ErrSpecials, f[1])
	}

	if f[2] != NoSpecialID {
		id, err := strconv.ParseInt(f[2], 10, 32)
		if err != nil || id < 0 {
			return s, fmt.Errorf("%w: id %q", ErrSpecials, f[2])
		}

		s.id, s.fixed = int32(id), true
	}

	return s, nil
}

// CheckSpecial gives ErrSpecials when a token of list has the family of s and its role
// (other than RoleOther) or its text.
//
// No benchmark: one line of ParseSpecials.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
func CheckSpecial(list []Special, s Special) error {
	for _, o := range list {
		switch {
		case o.family != s.family:
		case o.role == s.role && s.role != RoleOther:
			return fmt.Errorf("%w: %s has two tokens with role %s",
				ErrSpecials, s.family, s.role)
		case o.text == s.text:
			return fmt.Errorf("%w: %s has %s two times", ErrSpecials, s.family, s.text)
		}
	}

	return nil
}

// Families gives the families of specials.txt.
//
// No benchmark: a list of constants.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: FamilyNanogptGo
func Families() []Family {
	return []Family{
		FamilyNanogptGo,
		FamilyGPT2,
		FamilyGPT4,
		FamilyNanochat,
		FamilyLlama3,
		FamilyQwen,
	}
}

// Roles gives the roles of the special tokens.
//
// No benchmark: a list of constants.
//
// Revisions:
//   - 2026-12-31 15:21: initial creation
//   - 2026-12-31 15:44: RolePad, RoleSystemStart, RoleSystemEnd
func Roles() []Role {
	return []Role{
		RoleDocStart,
		RoleDocEnd,
		RolePad,
		RoleSystemStart,
		RoleSystemEnd,
		RoleUserStart,
		RoleUserEnd,
		RoleAssistantStart,
		RoleAssistantEnd,
		RoleToolStart,
		RoleToolEnd,
		RoleOutputStart,
		RoleOutputEnd,
		RoleHeaderStart,
		RoleHeaderEnd,
		RoleMessageStart,
		RoleMessageEnd,
		RoleFimPrefix,
		RoleFimMiddle,
		RoleFimSuffix,
		RolePromptEnd,
		RoleOther,
	}
}
