#include "view.h"
#include <vtkPNGWriter.h>
#include <vtkWindowToImageFilter.h>
#include <array>
#include <algorithm>
#include <vtkActor.h>
#include <vtkCamera.h>
#include <vtkCellType.h>
#include <vtkDataSetMapper.h>
#include <vtkDoubleArray.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkUnstructuredGrid.h>
#include <cmath>

void show_mesh(const torchfea_mesh_view &p_mesh, std::span<const double> p_displacement,
               const std::filesystem::path &p_render_dir)
{
    for (bool deformed : {true, false})
    {
        vtkNew<vtkPoints> points;
        points->SetDataTypeToDouble();
        vtkNew<vtkDoubleArray> magnitude;
        magnitude->SetName("Displacement magnitude");
        for (size_t node_index = 0; node_index < p_mesh.m_node_count; ++node_index)
        {
            const auto offset = p_displacement.subspan(3 * node_index, 3);
            std::array<double, 3> coordinates{};
            std::copy_n(p_mesh.m_nodes + 3 * node_index, 3, coordinates.begin());
            if (deformed)
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    coordinates[axis] += offset[axis];
                }
            }
            points->InsertNextPoint(coordinates.data());
            magnitude->InsertNextValue(std::hypot(offset[0], offset[1], offset[2]));
        }
        vtkNew<vtkUnstructuredGrid> mesh;
        mesh->SetPoints(points);
        if (deformed)
        {
            for (size_t side = 0; side < p_mesh.m_face_count; ++side)
            {
                auto face = p_mesh.m_faces + 3 * side;
                vtkIdType ids[] = {face[0], face[1], face[2]};
                mesh->InsertNextCell(VTK_TRIANGLE, 3, ids);
            }
            mesh->GetPointData()->SetScalars(magnitude);
        }
        else
        {
            for (size_t element = 0; element < p_mesh.m_element_count; ++element)
            {
                auto tet = p_mesh.m_elements + 4 * element;
                vtkIdType ids[] = {tet[0], tet[1], tet[2], tet[3]};
                mesh->InsertNextCell(VTK_TETRA, 4, ids);
            }
        }
        vtkNew<vtkDataSetMapper> mapper;
        mapper->SetInputData(mesh);
        if (deformed)
        {
            mapper->SetScalarRange(magnitude->GetRange());
        }
        vtkNew<vtkActor> actor;
        actor->SetMapper(mapper);
        actor->GetProperty()->SetEdgeVisibility(!deformed);
        vtkNew<vtkRenderer> renderer;
        renderer->AddActor(actor);
        renderer->GetActiveCamera()->SetPosition(1, 1, 0.75);
        renderer->GetActiveCamera()->SetViewUp(0, 0, 1);
        renderer->ResetCamera();
        vtkNew<vtkRenderWindow> window;
        window->SetWindowName(deformed ? "Deformed exterior" : "Undeformed C3D4 mesh");
        window->SetSize(900, 700);
        window->AddRenderer(renderer);
        vtkNew<vtkRenderWindowInteractor> interaction;
        interaction->SetRenderWindow(window);
        window->SetOffScreenRendering(!p_render_dir.empty());
        window->Render();
        if (p_render_dir.empty())
        {
            interaction->Start();
        }
        else
        {
            vtkNew<vtkWindowToImageFilter> capture;
            capture->SetInput(window);
            capture->ReadFrontBufferOff();
            vtkNew<vtkPNGWriter> writer;
            writer->SetInputConnection(capture->GetOutputPort());
            const auto file = p_render_dir / (deformed ? "deformed.png" : "mesh.png");
            writer->SetFileName(file.string().c_str());
            writer->Write();
            if (writer->GetErrorCode() != 0)
            {
                throw std::runtime_error("Cannot write " + file.string());
            }
        }
    }
}
