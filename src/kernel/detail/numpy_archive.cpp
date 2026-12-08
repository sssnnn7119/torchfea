#include "detail/numpy_archive.h"
#include "detail/serialization.h"

#include <torch/types.h>
#include <zip.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <regex>
#include <stdexcept>

namespace torchfea::detail
{
    namespace
    {
        constexpr std::pair<at::ScalarType, std::string_view> dtypes[]{
            {at::kBool, "b1"},         {at::kByte, "u1"},          {at::kChar, "i1"},   {at::kShort, "i2"},
            {at::kInt, "i4"},          {at::kLong, "i8"},          {at::kUInt16, "u2"}, {at::kUInt32, "u4"},
            {at::kUInt64, "u8"},       {at::kHalf, "f2"},          {at::kFloat, "f4"},  {at::kDouble, "f8"},
            {at::kComplexFloat, "c8"}, {at::kComplexDouble, "c16"}};
        std::string dtype_name(const at::ScalarType p_type)
        {
            for (const auto &[type, name] : dtypes)
            {
                if (type == p_type)
                {
                    return std::string(name);
                }
            }
            throw std::invalid_argument("Unsupported NumPy tensor dtype.");
        }
        int64_t count(const std::vector<int64_t> &p_shape)
        {
            int64_t n = 1;
            for (const auto d : p_shape)
            {
                if (d < 0 || (d && n > std::numeric_limits<int64_t>::max() / d))
                {
                    throw std::invalid_argument("Invalid NumPy array shape.");
                }
                n *= d;
            }
            return n;
        }
        torch::Tensor array(const std::string &p_dtype, const std::vector<int64_t> &p_shape,
                            const bool p_fortran, const std::string_view p_bytes)
        {
            const bool prefix =
                !p_dtype.empty() && std::string_view("<>|=").find(p_dtype[0]) != std::string_view::npos;
            const auto name = std::string_view(p_dtype).substr(prefix);
            for (const auto &[type, code] : dtypes)
            {
                if (code != name)
                {
                    continue;
                }
                const auto n = count(p_shape);
                const auto width = c10::elementSize(type);
                if (p_bytes.size() % width || p_bytes.size() / width != static_cast<uint64_t>(n))
                {
                    throw std::invalid_argument("Incorrect NumPy array byte count.");
                }
                auto result = torch::empty({n}, type);
                if (n)
                {
                    std::memcpy(result.mutable_data_ptr(), p_bytes.data(), p_bytes.size());
                }
                if (prefix && ((p_dtype[0] == '>' && std::endian::native == std::endian::little) ||
                               (p_dtype[0] == '<' && std::endian::native == std::endian::big)))
                {
                    const auto component = c10::isComplexType(type) ? width / 2 : width;
                    auto *data = static_cast<char *>(result.mutable_data_ptr());
                    for (size_t i = 0; i < p_bytes.size(); i += component)
                    {
                        std::reverse(data + i, data + i + component);
                    }
                }
                if (p_fortran && p_shape.size() > 1)
                {
                    const std::vector<int64_t> reversed(p_shape.rbegin(), p_shape.rend());
                    std::vector<int64_t> axes(p_shape.size());
                    std::iota(axes.rbegin(), axes.rend(), 0);
                    return result.reshape(reversed).permute(axes);
                }
                return result.reshape(p_shape);
            }
            throw std::invalid_argument("Unsupported NumPy dtype '" + p_dtype + "'.");
        }
        void uint_bytes(std::string &p_out, const uint64_t p_value, const size_t p_width)
        {
            for (size_t i = 0; i < p_width; ++i)
            {
                p_out.push_back(static_cast<char>(p_value >> (i * 8)));
            }
        }
        c10::IValue tuple(std::vector<c10::IValue> p_values)
        {
            return c10::ivalue::Tuple::create(std::move(p_values));
        }
        std::vector<c10::IValue> sequence(const c10::IValue &p_value)
        {
            if (p_value.isTuple())
            {
                return p_value.toTupleRef().elements().vec();
            }
            if (p_value.isList())
            {
                return p_value.toList().vec();
            }
            throw std::invalid_argument("Expected a sequence in the NumPy archive.");
        }

        // Emits only Python's data opcodes and NumPy's array/dtype constructors.
        class PickleWriter
        {
          public:
            std::string encode(const c10::IValue &p_value, const bool p_vector)
            {
                this->m_out.assign("\x80\x03", 2);
                const auto items = p_vector ? sequence(p_value) : std::vector<c10::IValue>{p_value};
                this->start_array();
                this->shape(p_vector ? std::vector<int64_t>{static_cast<int64_t>(items.size())}
                                     : std::vector<int64_t>{});
                this->dtype("O8", '|');
                this->m_out += "\x89]";
                for (const auto &item : items)
                {
                    this->value(item);
                    this->m_out += 'a';
                }
                this->m_out += "tb.";
                return std::move(this->m_out);
            }

          private:
            std::string m_out;
            void sized(const char p_code, const std::string_view p_data)
            {
                if (p_data.size() > std::numeric_limits<uint32_t>::max())
                {
                    throw std::length_error("Object pickle field exceeds the protocol 3 limit.");
                }
                this->m_out += p_code;
                uint_bytes(this->m_out, p_data.size(), 4);
                this->m_out += p_data;
            }
            void integer(const int64_t p_value)
            {
                if (p_value >= 0 && p_value < 256)
                {
                    this->m_out += 'K';
                    uint_bytes(this->m_out, p_value, 1);
                }
                else if (p_value >= INT32_MIN && p_value <= INT32_MAX)
                {
                    this->m_out += 'J';
                    uint_bytes(this->m_out, p_value, 4);
                }
                else
                {
                    this->m_out += "\x8a\x08";
                    uint_bytes(this->m_out, p_value, 8);
                }
            }
            void shape(const std::vector<int64_t> &p_shape)
            {
                this->m_out += '(';
                for (const auto dimension : p_shape)
                {
                    this->integer(dimension);
                }
                this->m_out += 't';
            }
            void start_array()
            {
                this->m_out += "cnumpy.core.multiarray\n_reconstruct\ncnumpy\nndarray\n";
                this->integer(0);
                this->m_out += "\x85";
                this->sized('B', "b");
                this->m_out += "\x87R(";
                this->integer(1);
            }
            void dtype(const std::string &p_name, const char p_order)
            {
                this->m_out += "cnumpy\ndtype\n";
                this->sized('X', std::string(1, p_order) + p_name);
                this->m_out += "\x85R";
            }
            void value(const c10::IValue &p_value)
            {
                if (p_value.isNone())
                {
                    this->m_out += 'N';
                }
                else if (p_value.isBool())
                {
                    this->m_out += p_value.toBool() ? '\x88' : '\x89';
                }
                else if (p_value.isInt())
                {
                    this->integer(p_value.toInt());
                }
                else if (p_value.isDouble())
                {
                    this->m_out += 'G';
                    const auto bits = std::bit_cast<uint64_t>(p_value.toDouble());
                    for (int i = 7; i >= 0; --i)
                    {
                        this->m_out += static_cast<char>(bits >> (i * 8));
                    }
                }
                else if (p_value.isString())
                {
                    this->sized('X', p_value.toStringRef());
                }
                else if (p_value.isTensor())
                {
                    const auto t = p_value.toTensor().detach().cpu().contiguous();
                    this->start_array();
                    this->shape(t.sizes().vec());
                    this->dtype(dtype_name(t.scalar_type()), t.element_size() == 1 ? '|'
                                                             : std::endian::native == std::endian::little
                                                                 ? '<'
                                                                 : '>');
                    this->m_out += '\x89';
                    this->sized('B', {static_cast<const char *>(t.const_data_ptr()), t.nbytes()});
                    this->m_out += "tb";
                }
                else if (p_value.isGenericDict())
                {
                    this->m_out += "}(";
                    for (const auto &item : p_value.toGenericDict())
                    {
                        this->value(python_key(item.key()));
                        this->value(item.value());
                    }
                    this->m_out += 'u';
                }
                else if (p_value.isList() || p_value.isTuple())
                {
                    this->m_out += p_value.isTuple() ? "(" : "](";
                    for (const auto &item : sequence(p_value))
                    {
                        this->value(item);
                    }
                    this->m_out += p_value.isTuple() ? 't' : 'e';
                }
                else
                {
                    throw std::invalid_argument("Unsupported value in NumPy object archive.");
                }
            }
        };

        class PickleReader
        {
          public:
            explicit PickleReader(const std::string_view p_bytes) : m_bytes(p_bytes) {}
            c10::IValue decode()
            {
                while (this->m_pos < this->m_bytes.size())
                {
                    const auto op = this->number(1);
                    switch (op)
                    {
                    case 0x80:
                        if (this->number(1) > 5)
                        {
                            throw std::invalid_argument("Unsupported pickle protocol.");
                        }
                        break;
                    case 0x95:
                        if (this->number(8) > this->m_bytes.size() - this->m_pos)
                        {
                            throw std::invalid_argument("Truncated pickle frame.");
                        }
                        break;
                    case '(':
                        this->m_marks.push_back(this->m_stack.size());
                        break;
                    case 'N':
                        this->push({});
                        break;
                    case 0x88:
                    case 0x89:
                        this->push(op == 0x88);
                        break;
                    case 'K':
                        this->push(static_cast<int64_t>(this->number(1)));
                        break;
                    case 'M':
                        this->push(static_cast<int64_t>(this->number(2)));
                        break;
                    case 'J':
                        this->push(static_cast<int64_t>(static_cast<int32_t>(this->number(4))));
                        break;
                    case 0x8a:
                    case 0x8b: {
                        const auto width = this->number(op == 0x8a ? 1 : 4);
                        if (width > 8)
                        {
                            throw std::out_of_range("Pickle integer out of range.");
                        }
                        auto bits = this->number(width);
                        if (width && width < 8 && (bits >> (8 * width - 1)))
                        {
                            bits |= ~uint64_t{} << (8 * width);
                        }
                        this->push(std::bit_cast<int64_t>(bits));
                        break;
                    }
                    case 'G': {
                        uint64_t bits = 0;
                        for (int i = 0; i < 8; ++i)
                        {
                            bits = (bits << 8) | this->number(1);
                        }
                        this->push(std::bit_cast<double>(bits));
                        break;
                    }
                    case 'X':
                    case 'B':
                    case 0x8c:
                    case 'C':
                    case 0x8d:
                    case 0x8e:
                    case 0x96: {
                        const auto size = this->number((op == 0x8c || op == 'C')  ? 1
                                                       : (op == 'X' || op == 'B') ? 4
                                                                                  : 8);
                        this->push(std::string(this->read(size)));
                        break;
                    }
                    case 'c': {
                        const auto module = this->line();
                        const auto name = this->line();
                        this->global(module, name);
                        break;
                    }
                    case 0x93: {
                        const auto name = this->pop_value().toStringRef();
                        const auto module = this->pop_value().toStringRef();
                        this->global(module, name);
                        break;
                    }
                    case 'R':
                        this->reduce();
                        break;
                    case 'b':
                        this->build();
                        break;
                    case ')':
                        this->push(tuple({}));
                        break;
                    case 't':
                        this->push(tuple(this->marked()));
                        break;
                    case 0x85:
                    case 0x86:
                    case 0x87:
                        this->push(tuple(this->take(op - 0x84)));
                        break;
                    case ']':
                        this->push(c10::impl::GenericList(c10::AnyType::get()));
                        break;
                    case '}':
                        this->push(c10::impl::GenericDict(c10::AnyType::get(), c10::AnyType::get()));
                        break;
                    case 'a':
                    case 'e': {
                        const auto values = op == 'a' ? this->take(1) : this->marked();
                        auto list = this->top().value.toList();
                        for (const auto &v : values)
                        {
                            list.push_back(v);
                        }
                        break;
                    }
                    case 's':
                    case 'u': {
                        const auto values = op == 's' ? this->take(2) : this->marked();
                        if (values.size() % 2)
                        {
                            throw std::invalid_argument("Invalid pickle dictionary.");
                        }
                        auto dict = this->top().value.toGenericDict();
                        for (size_t i = 0; i < values.size(); i += 2)
                        {
                            dict.insert_or_assign(dictionary_key(values[i]), values[i + 1]);
                        }
                        break;
                    }
                    case 0x94:
                        this->m_memo[this->m_memo.size()] = this->top_ptr();
                        break;
                    case 'q':
                    case 'r':
                        this->m_memo[this->number(op == 'q' ? 1 : 4)] = this->top_ptr();
                        break;
                    case 'h':
                    case 'j': {
                        const auto entry = this->m_memo.at(this->number(op == 'h' ? 1 : 4));
                        if ((entry->value.isList() || entry->value.isGenericDict()) &&
                            std::find(this->m_stack.begin(), this->m_stack.end(), entry) !=
                                this->m_stack.end())
                        {
                            throw std::invalid_argument("Cyclic model attributes cannot be restored.");
                        }
                        this->m_stack.push_back(entry);
                        break;
                    }
                    case '.':
                        if (this->m_stack.size() != 1 || !this->m_marks.empty())
                        {
                            throw std::invalid_argument("Invalid pickle stack at end of archive.");
                        }
                        return this->pop_value();
                    default:
                        throw std::invalid_argument("Unsupported NumPy pickle opcode " + std::to_string(op) +
                                                    ".");
                    }
                }
                throw std::invalid_argument("Incomplete NumPy object archive.");
            }

          private:
            enum class Kind
            {
                value,
                global,
                dtype,
                array
            };
            struct Item
            {
                c10::IValue value;
                Kind kind = Kind::value;
            };
            const std::string_view m_bytes;
            size_t m_pos = 0;
            std::vector<std::shared_ptr<Item>> m_stack;
            std::vector<size_t> m_marks;
            std::map<size_t, std::shared_ptr<Item>> m_memo;

            std::string_view read(const uint64_t p_size)
            {
                if (p_size > this->m_bytes.size() - this->m_pos)
                {
                    throw std::invalid_argument("Truncated NumPy pickle.");
                }
                const auto result = this->m_bytes.substr(this->m_pos, p_size);
                this->m_pos += p_size;
                return result;
            }
            uint64_t number(const size_t p_width)
            {
                const auto bytes = this->read(p_width);
                uint64_t result = 0;
                for (size_t i = 0; i < p_width; ++i)
                {
                    result |= uint64_t(static_cast<unsigned char>(bytes[i])) << (8 * i);
                }
                return result;
            }
            std::string line()
            {
                const auto end = this->m_bytes.find('\n', this->m_pos);
                if (end == this->m_bytes.npos)
                {
                    throw std::invalid_argument("Truncated pickle global.");
                }
                const auto result = this->read(end - this->m_pos);
                ++this->m_pos;
                return std::string(result);
            }
            void push(c10::IValue p_value, const Kind p_kind = Kind::value)
            {
                this->m_stack.push_back(std::make_shared<Item>(Item{std::move(p_value), p_kind}));
            }
            std::shared_ptr<Item> top_ptr() const
            {
                if (this->m_stack.empty())
                {
                    throw std::invalid_argument("Empty pickle stack.");
                }
                return this->m_stack.back();
            }
            Item &top() const
            {
                return *this->top_ptr();
            }
            std::shared_ptr<Item> pop()
            {
                const auto result = this->top_ptr();
                this->m_stack.pop_back();
                return result;
            }
            c10::IValue pop_value()
            {
                return this->pop()->value;
            }
            std::vector<c10::IValue> take(const size_t p_count)
            {
                if (p_count > this->m_stack.size())
                {
                    throw std::invalid_argument("Incomplete pickle sequence.");
                }
                std::vector<c10::IValue> values(p_count);
                for (size_t i = p_count; i > 0; --i)
                {
                    values[i - 1] = this->pop_value();
                }
                return values;
            }
            std::vector<c10::IValue> marked()
            {
                if (this->m_marks.empty())
                {
                    throw std::invalid_argument("Missing pickle mark.");
                }
                const auto mark = this->m_marks.back();
                this->m_marks.pop_back();
                return this->take(this->m_stack.size() - mark);
            }
            void global(const std::string &p_module, const std::string &p_name)
            {
                const bool numpy = p_module == "numpy";
                const bool multiarray =
                    p_module == "numpy.core.multiarray" || p_module == "numpy._core.multiarray";
                if (!(numpy && (p_name == "ndarray" || p_name == "dtype")) &&
                    !(multiarray && (p_name == "_reconstruct" || p_name == "scalar")))
                {
                    throw std::invalid_argument("Unsupported object type in NumPy pickle: " + p_module + "." +
                                                p_name);
                }
                this->push(p_name, Kind::global);
            }
            void reduce()
            {
                const auto args = sequence(this->pop_value());
                const auto fn = this->pop();
                if (fn->kind != Kind::global)
                {
                    throw std::invalid_argument("Invalid NumPy constructor.");
                }
                const auto name = fn->value.toStringRef();
                if (name == "_reconstruct")
                {
                    this->push({}, Kind::array);
                }
                else if (name == "dtype")
                {
                    this->push(args.at(0).toStringRef(), Kind::dtype);
                }
                else if (name == "scalar")
                {
                    this->push(array(args.at(0).toStringRef(), {}, false, args.at(1).toStringRef()).item());
                }
                else
                {
                    throw std::invalid_argument("Unsupported NumPy pickle reduction.");
                }
            }
            void build()
            {
                const auto state = sequence(this->pop_value());
                auto &object = this->top();
                if (object.kind == Kind::dtype)
                {
                    const auto byteorder = state.at(1).toStringRef();
                    auto name = object.value.toStringRef();
                    if (name.empty())
                    {
                        throw std::invalid_argument("Empty NumPy dtype.");
                    }
                    if (std::string_view("<>|=").find(name[0]) != std::string_view::npos)
                    {
                        name.erase(0, 1);
                    }
                    object.value = byteorder + name;
                }
                else if (object.kind == Kind::array)
                {
                    std::vector<int64_t> shape;
                    for (const auto &v : sequence(state.at(1)))
                    {
                        shape.push_back(v.toInt());
                    }
                    const auto dtype = state.at(2).toStringRef();
                    if (dtype == "O" || dtype == "O8" || dtype == "O4" || dtype == "|O8" || dtype == "|O4")
                    {
                        const auto values = sequence(state.at(4));
                        if (static_cast<uint64_t>(count(shape)) != values.size())
                        {
                            throw std::invalid_argument("Inconsistent NumPy object array shape.");
                        }
                        object.value = shape.empty() ? values.at(0) : tuple(values);
                    }
                    else
                    {
                        object.value = array(dtype, shape, state.at(3).toBool(), state.at(4).toStringRef());
                    }
                    object.kind = Kind::value;
                }
                else
                {
                    throw std::invalid_argument("Unsupported NumPy pickle build operation.");
                }
            }
        };
        std::u32string codepoints(const std::string_view p_text)
        {
            std::u32string result;
            for (size_t i = 0; i < p_text.size();)
            {
                const auto first = static_cast<uint8_t>(p_text[i++]);
                if (first < 128)
                {
                    result.push_back(first);
                    continue;
                }
                const size_t n = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
                uint32_t value = first & (0x7f >> (n + 1));
                if (first < 0xc2 || first > 0xf4 || n > p_text.size() - i)
                {
                    throw std::invalid_argument("Invalid UTF-8 in NumPy string.");
                }
                for (size_t j = 0; j < n; ++j)
                {
                    const auto next = static_cast<uint8_t>(p_text[i++]);
                    if ((next & 0xc0) != 0x80)
                    {
                        throw std::invalid_argument("Invalid UTF-8 continuation.");
                    }
                    value = (value << 6) | (next & 63);
                }
                if ((n == 2 && value < 0x800) || (n == 3 && value < 0x10000) ||
                    (value >= 0xd800 && value <= 0xdfff) || value > 0x10ffff)
                {
                    throw std::invalid_argument("Invalid Unicode scalar.");
                }
                result.push_back(value);
            }
            return result;
        }
        std::string unicode_string(const std::string_view p_bytes, const bool p_big_endian)
        {
            std::string result;
            if (p_bytes.size() % 4)
            {
                throw std::invalid_argument("Invalid NumPy Unicode length.");
            }
            for (size_t i = 0; i < p_bytes.size(); i += 4)
            {
                uint32_t value = 0;
                for (int j = 0; j < 4; ++j)
                {
                    value =
                        (value << 8) | static_cast<unsigned char>(p_bytes[i + (p_big_endian ? j : 3 - j)]);
                }
                if (value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff))
                {
                    throw std::invalid_argument("Invalid NumPy Unicode scalar.");
                }
                if (value < 128)
                {
                    result.push_back(static_cast<char>(value));
                }
                else
                {
                    const int tail = value < 0x800 ? 1 : value < 0x10000 ? 2 : 3;
                    result.push_back(static_cast<char>((0xff << (7 - tail)) | (value >> (6 * tail))));
                    for (int j = tail - 1; j >= 0; --j)
                    {
                        result.push_back(static_cast<char>(0x80 | ((value >> (6 * j)) & 63)));
                    }
                }
            }
            while (!result.empty() && !result.back())
            {
                result.pop_back();
            }
            return result;
        }
        std::string encode_npy(const c10::IValue &p_value, const bool p_vector)
        {
            std::string descr;
            std::vector<int64_t> shape;
            std::string data;
            if (p_value.isString())
            {
                const auto chars = codepoints(p_value.toStringRef());
                descr = "<U" + std::to_string(std::max<size_t>(1, chars.size()));
                for (const auto ch : chars)
                {
                    uint_bytes(data, ch, 4);
                }
                if (chars.empty())
                {
                    uint_bytes(data, 0, 4);
                }
            }
            else if (p_value.isTensor() || p_value.isDouble() || p_value.isBool() || p_value.isInt())
            {
                const auto t = p_value.isTensor()   ? p_value.toTensor().detach().cpu().contiguous()
                               : p_value.isDouble() ? torch::scalar_tensor(p_value.toDouble(), torch::kDouble)
                               : p_value.isBool()   ? torch::scalar_tensor(p_value.toBool(), torch::kBool)
                                                    : torch::scalar_tensor(p_value.toInt(), torch::kLong);
                descr = (t.element_size() == 1                        ? "|"
                         : std::endian::native == std::endian::little ? "<"
                                                                      : ">") +
                        dtype_name(t.scalar_type());
                shape = t.sizes().vec();
                if (t.nbytes())
                {
                    data.assign(static_cast<const char *>(t.const_data_ptr()), t.nbytes());
                }
            }
            else
            {
                descr = "|O";
                if (p_vector)
                {
                    shape = {static_cast<int64_t>(sequence(p_value).size())};
                }
                data = PickleWriter().encode(p_value, p_vector);
            }
            std::string dims;
            for (const auto dim : shape)
            {
                if (!dims.empty())
                {
                    dims += ", ";
                }
                dims += std::to_string(dim);
            }
            if (shape.size() == 1)
            {
                dims += ',';
            }
            auto header = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
            header += std::string((64 - (10 + header.size() + 1) % 64) % 64, ' ') + '\n';
            std::string result("\x93NUMPY\x01\x00", 8);
            uint_bytes(result, header.size(), 2);
            result += header;
            result += data;
            return result;
        }
        c10::IValue decode_npy(const std::string_view p_bytes)
        {
            if (p_bytes.size() < 10 || !p_bytes.starts_with("\x93NUMPY"))
            {
                throw std::invalid_argument("Invalid NumPy archive member.");
            }
            const auto version = static_cast<unsigned char>(p_bytes[6]);
            if (version < 1 || version > 3)
            {
                throw std::invalid_argument("Unsupported NumPy file version.");
            }
            const size_t prefix = version == 1 ? 10 : 12;
            if (p_bytes.size() < prefix)
            {
                throw std::invalid_argument("Truncated NumPy header.");
            }
            size_t length = 0;
            for (size_t i = 8; i < prefix; ++i)
            {
                length |= size_t(static_cast<unsigned char>(p_bytes[i])) << (8 * (i - 8));
            }
            if (length > p_bytes.size() - prefix)
            {
                throw std::invalid_argument("Truncated NumPy header.");
            }
            const std::string header(p_bytes.substr(prefix, length));
            const auto data = p_bytes.substr(prefix + length);
            static const std::regex keys(R"rx(['"]descr['"]\s*:\s*['"]([^'"]+)['"])rx");
            static const std::regex dimensions(R"rx(['"]shape['"]\s*:\s*\(([^)]*)\))rx");
            static const std::regex order(R"rx(['"]fortran_order['"]\s*:\s*(True|False))rx");
            std::smatch match;
            if (!std::regex_search(header, match, keys))
            {
                throw std::invalid_argument("Missing NumPy dtype.");
            }
            const std::string dtype = match[1];
            if (!std::regex_search(header, match, dimensions))
            {
                throw std::invalid_argument("Missing NumPy shape.");
            }
            const std::string dims = match[1];
            std::vector<int64_t> shape;
            for (size_t i = 0; i < dims.size();)
            {
                if (dims[i] == ' ' || dims[i] == ',')
                {
                    ++i;
                    continue;
                }
                int64_t d;
                const auto r = std::from_chars(dims.data() + i, dims.data() + dims.size(), d);
                if (r.ec != std::errc{} || d < 0)
                {
                    throw std::invalid_argument("Invalid NumPy dimension.");
                }
                shape.push_back(d);
                i = r.ptr - dims.data();
            }
            if (!std::regex_search(header, match, order))
            {
                throw std::invalid_argument("Missing NumPy layout.");
            }
            if (dtype.find('O') != dtype.npos)
            {
                return PickleReader(data).decode();
            }
            if (dtype.find('U') != dtype.npos && count(shape) == 1)
            {
                return unicode_string(data, dtype.front() == '>');
            }
            if (dtype.find('S') != dtype.npos && count(shape) == 1)
            {
                return std::string(data.substr(0, data.find('\0')));
            }
            return array(dtype, shape, match[1] == "True", data);
        }
        std::string path_bytes(const std::filesystem::path &p_path)
        {
            const auto path = p_path.u8string();
            return {reinterpret_cast<const char *>(path.data()), path.size()};
        }
    } // namespace

    std::map<std::string, c10::IValue> load_npz(const std::filesystem::path &p_path)
    {
        int error = 0;
        std::unique_ptr<zip_t, decltype(&zip_discard)> file(
            zip_open(path_bytes(p_path).c_str(), ZIP_RDONLY, &error), zip_discard);
        if (!file)
        {
            throw std::runtime_error("Cannot open NumPy archive: " + path_bytes(p_path));
        }
        std::map<std::string, c10::IValue> result;
        const auto entries = zip_get_num_entries(file.get(), 0);
        for (zip_int64_t i = 0; i < entries; ++i)
        {
            zip_stat_t info;
            if (zip_stat_index(file.get(), i, 0, &info) < 0)
            {
                throw std::runtime_error(zip_strerror(file.get()));
            }
            std::string key = info.name;
            if (!key.ends_with(".npy"))
            {
                continue;
            }
            key.resize(key.size() - 4);
            std::unique_ptr<zip_file_t, decltype(&zip_fclose)> member(zip_fopen_index(file.get(), i, 0),
                                                                      zip_fclose);
            if (!member)
            {
                throw std::runtime_error(zip_strerror(file.get()));
            }
            std::string bytes;
            std::array<char, 65536> buffer;
            for (;;)
            {
                const auto n = zip_fread(member.get(), buffer.data(), buffer.size());
                if (n < 0)
                {
                    throw std::runtime_error(zip_file_strerror(member.get()));
                }
                if (!n)
                {
                    break;
                }
                bytes.append(buffer.data(), static_cast<size_t>(n));
            }
            result.emplace(key, decode_npy(bytes));
        }
        return result;
    }

    void savez_compressed(const std::filesystem::path &p_path,
                          const std::map<std::string, c10::IValue> &p_archive)
    {
        auto path = p_path;
        if (!path_bytes(path).ends_with(".npz"))
        {
            path += ".npz";
        }
        std::map<std::string, std::string> buffers;
        for (const auto &[key, value] : p_archive)
        {
            buffers.emplace(key + ".npy", encode_npy(value, key == "data"));
        }
        int error = 0;
        std::unique_ptr<zip_t, decltype(&zip_discard)> file(
            zip_open(path_bytes(path).c_str(), ZIP_CREATE | ZIP_TRUNCATE, &error), zip_discard);
        if (!file)
        {
            throw std::runtime_error("Cannot create NumPy archive: " + path_bytes(path));
        }
        for (const auto &[name, bytes] : buffers)
        {
            auto *source = zip_source_buffer(file.get(), bytes.data(), bytes.size(), 0);
            if (!source)
            {
                throw std::runtime_error(zip_strerror(file.get()));
            }
            const auto index = zip_file_add(file.get(), name.c_str(), source, ZIP_FL_ENC_UTF_8);
            if (index < 0)
            {
                zip_source_free(source);
                throw std::runtime_error(zip_strerror(file.get()));
            }
            if (zip_set_file_compression(file.get(), index, ZIP_CM_DEFLATE, 6) < 0)
            {
                throw std::runtime_error(zip_strerror(file.get()));
            }
        }
        if (zip_close(file.get()) < 0)
        {
            throw std::runtime_error(zip_strerror(file.get()));
        }
        file.release();
    }
} // namespace torchfea::detail
