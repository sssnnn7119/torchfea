#include "bindings/contact_search.h"
#include <ckdtree_decl.h>
#include <numeric>
#include <torch/library.h>

namespace torchfea
{
    namespace
    {
        /// Owns the buffers borrowed by SciPy's native cKDTree interface.
        class Tree
        {
            Tensor m_data, m_maxes, m_mins;
            std::vector<intptr_t> m_indices;
            std::vector<ckdtreenode> m_nodes;
            ckdtree m_tree{};

          public:
            /// Builds the reference tree with leafsize 16, compact nodes and median splits.
            /// @param[in] p_data Cartesian midpoint positions.
            explicit Tree(const Tensor &p_data)
            {
                TORCH_CHECK_VALUE(p_data.dim() == 2 && p_data.size(1) == 3 && p_data.isfinite().all().item<bool>(),
                                  "Contact midpoints must be finite Cartesian coordinates");
                this->m_data = p_data.to(at::kCPU, at::kDouble).contiguous();
                this->m_maxes = p_data.size(0) ? std::get<0>(this->m_data.max(0)) : at::zeros({3}, at::kDouble);
                this->m_mins = p_data.size(0) ? std::get<0>(this->m_data.min(0)) : at::zeros({3}, at::kDouble);
                this->m_indices.resize(p_data.size(0));
                std::iota(this->m_indices.begin(), this->m_indices.end(), 0);
                this->m_tree.tree_buffer = &this->m_nodes;
                this->m_tree.raw_data = this->m_data.mutable_data_ptr<double>();
                this->m_tree.n = p_data.size(0);
                this->m_tree.m = 3;
                this->m_tree.leafsize = 16;
                this->m_tree.raw_maxes = this->m_maxes.mutable_data_ptr<double>();
                this->m_tree.raw_mins = this->m_mins.mutable_data_ptr<double>();
                this->m_tree.raw_indices = this->m_indices.data();
                auto maxes = this->m_maxes.clone(), mins = this->m_mins.clone();
                build_ckdtree(&this->m_tree, 0, this->m_tree.n, maxes.mutable_data_ptr<double>(),
                               mins.mutable_data_ptr<double>(), 1, 1);
                this->m_tree.ctree = this->m_nodes.data();
                this->m_tree.size = this->m_nodes.size();
                for (auto &node : this->m_nodes)
                    if (node.split_dim >= 0)
                    {
                        node.less = this->m_nodes.data() + node._less;
                        node.greater = this->m_nodes.data() + node._greater;
                    }
            }

            /// Returns the borrowed tree for the duration of one native query.
            const ckdtree &get() const { return this->m_tree; }
        };
    } // namespace

    Tensor query_contact_pairs(const Tensor &p_first, const Tensor &p_second, double p_radius, bool p_self_contact)
    {
        const Tree first(p_first);
        std::vector<int64_t> rows, columns;
        if (p_self_contact)
        {
            std::vector<ordered_pair> pairs;
            query_pairs(&first.get(), p_radius, 2., 0., &pairs);
            for (const auto &pair : pairs)
            {
                rows.push_back(pair.i);
                columns.push_back(pair.j);
            }
        }
        else
        {
            const Tree second(p_second);
            std::vector<coo_entry> pairs;
            sparse_distance_matrix(&first.get(), &second.get(), 2., p_radius, &pairs);
            for (const auto &pair : pairs)
            {
                rows.push_back(pair.i);
                columns.push_back(pair.j);
            }
        }
        return at::stack({at::tensor(rows, at::kLong), at::tensor(columns, at::kLong)});
    }

    TORCH_LIBRARY_FRAGMENT(torchfea, m)
    {
        m.def("query_contact_pairs", torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, TORCH_FN(query_contact_pairs)));
    }
} // namespace torchfea
