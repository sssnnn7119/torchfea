#include "numpy_archive.h"

#include <zip.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>

namespace torchfea::compat
{
    namespace
    {
        constexpr std::pair<at::ScalarType, std::string_view> dtypes[]{
            {at::kBool, "b1"},         {at::kByte, "u1"},          {at::kChar, "i1"},   {at::kShort, "i2"},
            {at::kInt, "i4"},          {at::kLong, "i8"},          {at::kUInt16, "u2"}, {at::kUInt32, "u4"},
            {at::kUInt64, "u8"},       {at::kHalf, "f2"},          {at::kFloat, "f4"},  {at::kDouble, "f8"},
            {at::kComplexFloat, "c8"}, {at::kComplexDouble, "c16"}};

        /// @param[in] p_shape NumPy array dimensions.
        /// @return Element count checked for overflow.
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

        /// @param[in] p_dtype NumPy scalar code including byte order.
        /// @param[in] p_shape Original dimensions.
        /// @param[in] p_fortran Whether the first index varies fastest.
        /// @param[in] p_bytes Packed numeric data.
        /// @return Independent CPU tensor with the original logical indexing.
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

        /// @param[in] p_values Ordered items.
        /// @return Heterogeneous tuple.
        c10::IValue tuple(std::vector<c10::IValue> p_values)
        {
            return c10::ivalue::Tuple::create(std::move(p_values));
        }

        /// @param[in] p_value A tuple or list.
        /// @return Ordered values from the sequence.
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

        /// LibTorch dictionary keys cannot be tuples. This prefix is outside valid Python UTF-8 strings.
        inline constexpr std::string_view tuple_key_prefix = "\xfftuple:";
        /// Encodes integer tuple keys used by the edge-to-midpoint map in a LibTorch dictionary.
        ///
        /// @param[in] p_key Python dictionary key.
        /// @return Hashable key for native storage.
        inline c10::IValue dictionary_key(const c10::IValue &p_key)
        {
            if (!p_key.isTuple())
            {
                return p_key;
            }
            std::string key(tuple_key_prefix);
            for (const auto &index : p_key.toTupleRef().elements())
            {
                key += std::to_string(index.toInt()) + ",";
            }
            return key;
        }

        /// Data-only pickle interpreter adapted from the pre-refactor NumPy reader.
        class PickleReader
        {
        public:
            /// @param[in] p_bytes Borrowed object array payload.
            explicit PickleReader(const std::string_view p_bytes) : m_bytes(p_bytes) {}

            /// @return The sole object left by the pickle stream.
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
                        auto list = this->top().m_value.toList();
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
                        auto dict = this->top().m_value.toGenericDict();
                        for (size_t i = 0; i < values.size(); i += 2)
                        {
                            TORCH_CHECK(dict.insert(dictionary_key(values[i]), values[i + 1]).second,
                                        "Duplicate legacy dictionary key.");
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
                        if ((entry->m_value.isList() || entry->m_value.isGenericDict()) &&
                            std::find(this->m_stack.begin(), this->m_stack.end(), entry) !=
                                this->m_stack.end())
                        {
                            throw std::invalid_argument("Cyclic model attributes cannot be restored.");
                        }
                        this->m_stack.push_back(entry);
                        break;
                    }
                    case '.':
                        if (this->m_stack.size() != 1 || !this->m_marks.empty() || this->m_pos != this->m_bytes.size())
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
                c10::IValue m_value; ///< Decoded data or a recognized NumPy identifier.
                Kind m_kind = Kind::value; ///< Pending NumPy construction state.
            };
            const std::string_view m_bytes; ///< Borrowed pickle stream.
            size_t m_pos = 0; ///< Offset of the next opcode or argument.
            std::vector<std::shared_ptr<Item>> m_stack; ///< Pending values and constructors.
            std::vector<size_t> m_marks; ///< Start indices for variable-length sequences.
            std::map<size_t, std::shared_ptr<Item>> m_memo; ///< Pickle identity table.

            /// @param[in] p_size Number of bytes to consume.
            /// @return Checked view of the next bytes.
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

            /// @param[in] p_width Integer width in bytes, at most eight.
            /// @return Unsigned little-endian integer.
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

            /// @return Next newline-terminated global name without the delimiter.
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

            /// Pushes a decoded item onto the stack.
            /// @param[in] p_value Item payload.
            /// @param[in] p_kind Constructor state for NumPy records.
            void push(c10::IValue p_value, const Kind p_kind = Kind::value)
            {
                this->m_stack.push_back(std::make_shared<Item>(Item{std::move(p_value), p_kind}));
            }

            /// @return Shared top item retained by memo references.
            std::shared_ptr<Item> top_ptr() const
            {
                if (this->m_stack.empty())
                {
                    throw std::invalid_argument("Empty pickle stack.");
                }
                return this->m_stack.back();
            }

            /// @return Mutable stack top for container construction.
            Item &top() const
            {
                return *this->top_ptr();
            }

            /// @return Removed top item with its constructor state.
            std::shared_ptr<Item> pop()
            {
                const auto result = this->top_ptr();
                this->m_stack.pop_back();
                return result;
            }

            /// @return Payload removed from the top of the stack.
            c10::IValue pop_value()
            {
                return this->pop()->m_value;
            }

            /// @param[in] p_count Number of items to pop.
            /// @return Removed items in their original order.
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

            /// @return Items above the most recent sequence marker.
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

            /// Recognizes only NumPy data constructors without resolving Python callables.
            /// @param[in] p_module Serialized module name.
            /// @param[in] p_name Requested constructor name.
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

            /// Interprets a NumPy array, scalar or dtype constructor.
            void reduce()
            {
                const auto args = sequence(this->pop_value());
                const auto fn = this->pop();
                if (fn->m_kind != Kind::global)
                {
                    throw std::invalid_argument("Invalid NumPy constructor.");
                }
                const auto name = fn->m_value.toStringRef();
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

            /// Completes a pending NumPy dtype or array from its saved state.
            void build()
            {
                const auto state = sequence(this->pop_value());
                auto &object = this->top();
                if (object.m_kind == Kind::dtype)
                {
                    const auto byteorder = state.at(1).toStringRef();
                    auto name = object.m_value.toStringRef();
                    if (name.empty())
                    {
                        throw std::invalid_argument("Empty NumPy dtype.");
                    }
                    if (std::string_view("<>|=").find(name[0]) != std::string_view::npos)
                    {
                        name.erase(0, 1);
                    }
                    object.m_value = byteorder + name;
                }
                else if (object.m_kind == Kind::array)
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
                        object.m_value = shape.empty() ? values.at(0) : tuple(values);
                    }
                    else
                    {
                        object.m_value = array(dtype, shape, state.at(3).toBool(), state.at(4).toStringRef());
                    }
                    object.m_kind = Kind::value;
                }
                else
                {
                    throw std::invalid_argument("Unsupported NumPy pickle build operation.");
                }
            }
        };

        /// @param[in] p_bytes Uncompressed data.npy member.
        /// @return Tagged controller data from a NumPy object array.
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
            const auto header = p_bytes.substr(prefix, length);
            TORCH_CHECK(header.find("'|O'") != header.npos || header.find("'|O8'") != header.npos,
                        "Expected an object array in data.npy.");
            return PickleReader(p_bytes.substr(prefix + length)).decode();
        }
    }  // namespace

    c10::IValue read_model_data(const std::filesystem::path &p_path)
    {
        const auto path = p_path.u8string();
        std::unique_ptr<zip_t, decltype(&zip_discard)> file(
            zip_open(reinterpret_cast<const char *>(path.c_str()), ZIP_RDONLY | ZIP_CHECKCONS, nullptr), zip_discard);
        TORCH_CHECK(file, "Cannot open legacy model: ", p_path);
        TORCH_CHECK(zip_name_locate(file.get(), "model_hash.npy", 0) >= 0, "Missing model_hash.npy in ", p_path);
        std::unique_ptr<zip_file_t, decltype(&zip_fclose)> member(
            zip_fopen(file.get(), "data.npy", 0), zip_fclose);
        TORCH_CHECK(member, "Missing data.npy in ", p_path);
        std::array<char, 65536> buffer;
        std::string bytes;
        while (const auto size = zip_fread(member.get(), buffer.data(), buffer.size()))
        {
            TORCH_CHECK(size > 0, "Corrupt data.npy in ", p_path);
            bytes.append(buffer.data(), static_cast<size_t>(size));
        }
        return decode_npy(bytes);
    }
}  // namespace torchfea::compat
