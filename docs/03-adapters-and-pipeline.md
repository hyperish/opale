# 03. 어댑터

**확정 · 2026-12-01** · `Cpu` 처리(§4)는 제안 · 레이 쿼리 표는 2026-12-02에 고침

## 1. 어댑터 계약 (확정, 2026-12-01)

어댑터는 Vulkan, D3D, Metal, WebGPU 네 가지입니다. `opale`은 어댑터에 아래 능력을 요구합니다. 기준 능력은 네 어댑터가 모두 제공하고, 선택 능력은 어댑터가 있다고 보고할 때만 씁니다([아키텍처](02-architecture.md) §2). 우선 능력은 어댑터가 주면 먼저 쓰고, 주지 않으면 기준 능력만으로 같은 이미지를 냅니다(2026-12-02 확정).

| 구분 | 능력 |
|---|---|
| 기준 | 연산 파이프라인, 저장 버퍼, 저장 텍스처, 버퍼 복사와 CPU 읽기, 큐 하나, 디바이스 상실 보고 |
| 우선 | 하드웨어 레이 쿼리 (2026-12-02까지는 선택 능력) |
| 선택 | 서브그룹, 64비트 정수 atomic, 바인딩 배열, 추가 연산 큐, 커널 시간 측정 |

어댑터 선택은 앱이 요청한 순서를 따르고, 요청이 없으면 플랫폼 기본값을 씁니다. Windows는 D3D, Apple 플랫폼은 Metal, Linux와 Android는 Vulkan, 브라우저는 WebGPU입니다.

## 2. 구현 방식: `wgpu` 위의 네 어댑터 (확정, 2026-12-01)

네 어댑터를 모두 `serge`와 같은 `wgpu =30.0.2`의 백엔드(`vulkan`, `dx12`, `metal`, `webgpu`) 위에 둡니다. 셰이더는 WGSL 하나로 쓰고 `wgpu`가 각 API로 번역합니다. 그러면 기준 경로가 네 어댑터에서 같은 코드로 돌고, `serge`의 외부 뷰포트와 같은 디바이스를 공유할 수 있습니다.

`wgpu`가 공개 API로 주지 않는 선택 능력은 `wgpu`의 HAL 접근(`Device::as_hal`)으로 각 API를 직접 다룹니다. `serge`도 같은 방법으로 Metal을 직접 씁니다. 2026-12-01에 `wgpu-types`·`wgpu-hal` 30.0.2 소스에서 확인한 지원 범위는 아래와 같습니다.

| 능력 | Vulkan | D3D12 | Metal | WebGPU |
|---|---|---|---|---|
| 레이 쿼리(`EXPERIMENTAL_RAY_QUERY`) | 실험 기능(`VK_KHR_ray_query`) | 실험 기능(DXR 1.1, 셰이더 모델 6.5 이상) | 실험 기능(macOS 15·iOS 18 이상, `supportsRaytracing`) | 없음 |
| 서브그룹(`SUBGROUP`) | 있음 | 있음 | 있음 | `wgpu`에서는 네이티브 전용 |
| 64비트 atomic min/max | 확장 필요 | SM 6.6+ | MSL 2.4+ | 없음 |
| 텍스처 바인딩 배열 | 있음 | 있음 | 있음 | 없음 |
| 저장 리소스 바인딩 배열 | 있음 | 없음 | 있음 | 없음 |
| 추가 큐 | `open_with_callback`으로 디바이스를 만들 때 추가 | HAL의 원시 디바이스로 생성 | HAL의 원시 디바이스로 생성 | 없음(`GPUDevice.queue` 하나) |

- 레이 쿼리는 세 네이티브 어댑터에서 `wgpu`의 공개 API로 됩니다(`wgpu-hal` 30.0.2 `vulkan/adapter.rs` 960~972행, `dx12/adapter.rs` 610~620행, `metal/adapter.rs` 1157행과 1326행, 2026-12-02 확인). 2026-12-01판 이 표는 D3D12와 Metal을 "없음"으로 적고 HAL로 붙여야 한다고 했는데, 틀렸습니다. 실험 기능이라 디바이스를 열 때 `ExperimentalFeatures`를 켜야 하고, 그 생성자는 `unsafe`입니다. 패치하지 않은 `wgpu` 30.0.2로 이 기기(Apple M5 Pro)의 Metal에서 레이 쿼리가 도는 것을 확인했습니다([구현 계획](05-implementation-plan.md) "하드웨어 레이 트레이싱"). Metal은 레이 트레이싱 전용 회로가 없는 GPU(Apple M1·M2)에서도 지원한다고 보고합니다. `wgpu-types` 30.0.2의 `EXPERIMENTAL_RAY_QUERY` 설명은 지원 플랫폼을 Vulkan으로만 적고 있는데, 실제로 기능을 켜는 것은 위 HAL 코드입니다. 2026-12-01판 표가 틀린 것도 그 설명을 따랐기 때문으로 보입니다.
- CI의 소프트웨어 구현 가운데 Mesa 25.2.8의 lavapipe(Ubuntu 24.04)는 레이 쿼리를 줍니다. WARP(Windows의 것과 NuGet 1.0.22), Android 에뮬레이터, macOS 러너의 가상 GPU("Apple Paravirtual device"), iOS 시뮬레이터, 브라우저의 WebGPU는 주지 않습니다(2026-12-02 CI). 엔진은 CPU에서 도는 구현에서는 폴백을 쓰므로([결정 기록](04-open-questions.md) 26), CI는 x86-64의 lavapipe에서 레이 쿼리를 따로 골라 하드웨어 경로의 테스트를 돌립니다. arm64의 lavapipe는 가속 구조를 만들다 죽습니다. 삼각형 하나의 BLAS와 TLAS만 만드는, `opale`의 코드가 없는 `wgpu` 프로그램에서도 그랬습니다(2026-12-02, Docker의 Ubuntu 24.04 arm64에서 재현). 그 Mesa는 CI와 같은 25.2.8(LLVM 20.1.2)이고, 같은 프로그램이 Mesa 26.3.1(LLVM 23.1.5)에서는 죽지 않았습니다(2026-12-03, Docker의 Fedora rawhide arm64). 두 판 모두 Vulkan 검증 레이어가 아무것도 알리지 않았습니다.
- HAL로 만든 추가 큐는 `wgpu`가 동기화하지 않습니다. 해당 큐와 `wgpu` 큐 사이의 펜스는 어댑터가 직접 관리합니다.
- 검토했다가 택하지 않은 방식은 어댑터를 각 API에 직접 작성하는 것입니다(Vulkan은 `ash`, D3D12는 `windows`, Metal은 `objc2-metal`). 위 표의 제약은 사라지지만, 네 API의 셰이더 번역과 메모리 관리를 직접 유지해야 하고 `serge`와의 디바이스 공유가 별도 상호 운용이 됩니다.
- D3D12의 셰이더 컴파일러 기본값은 `Auto`입니다. 정적으로 링크한 DXC, PATH의 `dxcompiler.dll`, FXC 순으로 고릅니다(`wgpu-types` 30.0.2 `Dx12Compiler`, 2026-12-01 확인). 어느 컴파일러로 기준 경로를 검증할지는 [구현 계획](05-implementation-plan.md)의 실행 환경 확인이 정합니다.

## 3. D3D의 범위 (확정, 2026-12-01)

"D3D"는 D3D12로 읽습니다. 스캐폴드의 백엔드 열거형이 `Dx12`이고, `wgpu`의 D3D 백엔드도 D3D12뿐입니다. D3D11은 지원하지 않습니다. OpenGL과 WebGL2도 네 어댑터에 들지 않습니다.

## 4. CPU 경로 (제안, 2026-12-01)

스캐폴드의 `GraphicsBackend::Cpu`는 없앱니다. 사용자가 정한 어댑터는 네 가지이고 `Cpu`는 거기에 없습니다. 기준 렌더러가 WebGPU로 정해져서 CPU 참조 구현도 필요하지 않습니다. GPU가 없는 CI 환경은 각 API의 소프트웨어 구현(Chrome의 SwiftShader, Mesa lavapipe, Windows WARP)으로 같은 어댑터를 돌립니다. 이 항목은 사용자가 승인한 권고에 없던 것이라 제안으로 둡니다.

## 5. 호스트 연결 (확정, 2026-12-01)

- **네이티브 실시간 뷰**: `serge` [외부 뷰포트 v1](https://github.com/hyperish/serge/blob/main/docs/03-adapters-and-pipeline.md#viewport-v1)을 따릅니다. 호스트가 디바이스, 큐, 색 타깃, 프레임 인코더를 소유하고, `opale`은 빌린 인코더에 실시간 뷰의 패스를 기록합니다. 슬롯 세대, 픽셀 형식·알파, 크기 변경, 디바이스 상실의 계약 원문은 `serge`가 가집니다.
- **웹 실시간 뷰**: 호스트의 전용 캔버스에 그립니다. 포인터 좌표는 호스트가 슬롯 기준 물리 픽셀로 바꿔 앱에 전달합니다([WebGPU 캔버스](https://www.w3.org/TR/webgpu/#canvas-rendering)).
- **최종 렌더**: 호스트 없이 돌 수 있습니다. 결과는 CPU에서 읽는 선형 HDR 버퍼와 AOV입니다.
- **미해결**: 외부 뷰포트 v1에서는 호스트가 디바이스와 큐를 소유합니다. 그런데 Vulkan에서 최종 렌더용 추가 큐를 쓰려면 디바이스를 만들 때 큐를 요청해야 합니다. 이 충돌은 [결정 기록](04-open-questions.md)에 미정으로 둡니다.

## 6. 가져오기와 저장 어댑터 (확정, 2026-12-01)

장면 가져오기는 glTF 2.0을 먼저 지원하고, OpenUSD는 미정입니다. 이미지 저장(EXR 등)도 어댑터 크레이트로 둡니다.
