# 01. 사용 API

**확정 · 2026-12-01** · 구현하면서 정한 세부는 제안으로 표시

## 1. 현재 코드

1단계의 API가 구현되어 있습니다. 스캐폴드의 설정 타입 `ViewportDesc`, `Extent2D`, `GraphicsBackend`, `Color`는 없앴습니다. `GraphicsBackend`의 `Cpu`를 없앤 것은 제안입니다([어댑터](03-adapters-and-pipeline.md) §4). [현재 API](../crates/opale/src/lib.rs)

## 2. 사용 순서 (확정, 2026-12-01)

DSL 없이 일반 Rust 값과 메서드로 조립합니다. 호출 순서와 각 단계가 보장하는 것이 계약입니다. 아래 코드는 구현된 API입니다. 이름과 인자는 구현하면서 정했습니다.

```rust
// 1. 엔진: 어댑터를 고르고 GPU 디바이스를 연다.
let engine = opale::Engine::new(opale::AdapterRequest::default()).await?;

// 2. 장면 편집: 어느 스레드에서든 열고, 커밋하면 새 버전이 된다.
let scene = engine.scene().clone(); // Send + Sync 핸들
let mut edit = scene.edit();
let mesh = edit.mesh(opale::Mesh::new(positions, indices)?.with_normals(normals)?);
let paint = edit.material(opale::OpenPbr { base_color, base_metalness: 1.0, ..Default::default() });
edit.instances(mesh, paint, &transforms);
edit.light(opale::Light::area(origin, edge_u, edge_v, radiance));
edit.environment(opale::Environment::Uniform(sky));
let version = edit.commit();

// 3. 실시간 뷰: 호스트가 프레임을 요청할 때마다 최신 버전을 그리고 누적한다.
let mut view = engine.view(camera, extent);
let frame = view.frame().await?; // 어느 버전을 그렸고 샘플이 몇 개 쌓였는지
let shown = view.image().await?;

// 4. 최종 렌더: 고정한 버전을 목표 샘플 수까지 점진적으로 그린다.
let mut job = engine.render(opale::RenderDesc {
    version,
    camera,
    extent,
    samples: 4096,
    settings: opale::Settings::default(),
});
let progress = job.advance().await?; // 묶음 하나를 그리고 지금까지의 샘플 수를 돌려준다
let preview = job.preview().await?; // 지금까지의 이미지
let image = job.finish().await?; // 남은 샘플을 그린 선형 HDR 이미지
```

- **편집**: `edit()`는 다른 스레드의 편집이나 진행 중인 렌더를 기다리지 않습니다. 커밋은 단조 증가하는 버전을 돌려줍니다. 두 편집이 동시에 커밋하면 커밋 순서대로 적용하고, 같은 항목을 바꿨다면 나중 커밋의 값이 남습니다.
- **실시간 뷰**: 정지 장면을 위해 별도 이벤트 루프를 돌리지 않습니다. 호스트가 프레임을 요청하면 그 시점의 최신 버전을 쓰고, 버전·카메라·크기가 그대로면 이전 프레임에 샘플을 더합니다. 크기의 한 축이 0이면 그리기를 쉬고, 복구되면 새 타깃에서 누적을 다시 시작합니다.
- **최종 렌더**: 시작할 때 받은 버전을 끝까지 씁니다. 그 뒤의 편집은 이 작업에 보이지 않습니다. 작업을 버리면 GPU 작업도 다음 묶음 경계에서 멈춥니다.
- **출력**: 최종 렌더의 결과는 CPU에서 읽을 수 있는 선형 `f32` RGBA 버퍼와 AOV입니다. 파일 형식(EXR 등)으로의 저장은 어댑터로 둡니다(미정).
- **오류**: 디바이스 상실, 메모리 부족, 어댑터가 요청한 기능을 지원하지 않는 경우는 패닉이 아니라 오류 값입니다.

## 3. 구현하면서 정한 것 (제안, 2026-12-01)

§2의 계약을 구현하면서 정한 세부입니다. 사용자가 승인한 스케치에 없던 내용이라 제안으로 둡니다.

- **최종 렌더는 기다리는 동안에만 진행합니다.** 엔진은 스레드나 비동기 실행기를 만들지 않습니다. `Job`은 `advance()`나 `finish()`를 기다리는 동안 묶음을 제출하고, 버리면 거기서 멈춥니다. 실시간 뷰와 함께 돌리려면 호스트가 `Job`을 다른 스레드나 다른 비동기 태스크에서 기다립니다. 브라우저에는 스레드가 없어서 네 어댑터에 같은 방식을 쓰려고 이렇게 정했습니다. 스케치의 `job.progress()`는 지금까지의 샘플 수만 돌려주고, 미리보기 이미지는 `job.preview()`가 읽어 옵니다.
- **네이티브에서는 기다리는 호출이 스레드를 막습니다.** `advance()`, `finish()`, `frame()`, `image()`, `preview()`는 `async`이지만, 네이티브 세 어댑터에서는 제출한 묶음이 끝날 때까지 호출한 스레드에서 디바이스를 기다립니다. 여러 태스크를 한 스레드에서 돌리는 실행기 위에서는 그동안 다른 태스크가 진행하지 못하므로, 호스트는 렌더를 전용 스레드에서 기다립니다. 브라우저에서는 스레드를 막지 않고 브라우저에 차례를 넘깁니다.
- **차례**: 한 엔진의 뷰와 최종 렌더는 디바이스에서 묶음 하나씩 번갈아 돕니다. 뷰가 기다리고 있으면 최종 렌더의 다음 묶음보다 먼저 돕니다. 최종 렌더가 기다리고 있으면 뷰의 묶음 둘 사이에 묶음 하나를 끼워 줍니다. 그래서 뷰가 쉬지 않고 프레임을 요청해도 최종 렌더가 멈추지 않습니다. 최종 렌더는 뷰가 함께 그리는 동안에는 묶음을 약 8 ms에 맞춰 줄이고, 뷰가 없으면 묶음을 키웁니다. 프레임 예산을 수치로 지키는 것은 3단계입니다.
- **기다리기 시작한 호출은 끝까지 기다리거나 버립니다.** `advance()`, `finish()`, `frame()`이 차례를 기다리는 동안 그 future를 폴링하지 않고 쥐고만 있으면, 다른 쪽이 그 차례가 끝나기를 기다리며 멈춥니다. future를 버리면 차례도 놓습니다.
- **AOV와 UV는 1단계에 없습니다.** 스케치의 `aovs`와 메시의 `uvs`는 2단계에서 넣습니다([구현 계획](05-implementation-plan.md)). 1단계의 `Image`는 선형 RGBA뿐입니다. 알파는 샘플이 있는 픽셀에서 1입니다.
- **면광원**: `Light::area(origin, edge_u, edge_v, radiance)`는 평행사변형입니다. `edge_u × edge_v` 쪽으로만 빛을 내고, 뒷면은 빛을 내지도 반사하지도 않습니다.
- **환경광**: `Environment::Uniform(radiance)`이거나 위도·경도 이미지(`Environment::image`)입니다.
- **설정**: `Settings`는 최대 반사 횟수(`max_bounces`), 시드, 광원을 찾는 방식(`Sampling`)입니다. `max_bounces`의 기본값 8은 속도를 위한 근사로, 그보다 많이 반사해야 닿는 빛을 잃습니다. 검증 렌더는 상한인 64(`Settings::MAX_BOUNCES`)를 씁니다. 세 번 산란한 뒤부터는 실은 빛이 적은 경로를 확률로 끝내는데, 평균을 바꾸지 않아서 설정으로 두지 않았습니다. `Sampling::Light`와 `Sampling::Material`은 해석적 검증에서 세 방식이 같은 값으로 수렴하는지 보려고 둔 것입니다. 샘플을 뽑는 수열(`Sequence`)도 고릅니다(제안, 2026-12-02). `Sequence::Sobol`은 화소마다 스크램블한 Sobol 수열이고 `Sequence::Random`은 독립 난수입니다. 둘은 같은 이미지로 수렴하고 잡음만 다릅니다. 기본값은 `Sequence::Sobol`입니다. 같은 조건에서 잰 결과([구현 계획](05-implementation-plan.md)의 "저불일치 수열")로 정했고, `Sequence::Random`은 비교와 검증에 씁니다.
- **광선을 찾는 방식 (제안, 2026-12-02)**: `AdapterRequest::tracing(Tracing)`으로 고릅니다. 기본값 `Tracing::Hardware`는 GPU가 하드웨어 레이 트레이싱(`wgpu`의 레이 쿼리)을 주면 그것을 쓰고, 아니면 WebGPU 폴백 경로를 씁니다. CPU에서 도는 구현(lavapipe, WARP, SwiftShader)은 레이 쿼리를 줘도 폴백을 씁니다. 테스트가 그런 구현에서 하드웨어 경로를 돌리도록 문서에서 숨긴 `AdapterRequest::ray_queries_on_the_cpu`가 있습니다([결정 기록](04-open-questions.md) 26). `Tracing::Compute`는 어느 어댑터에서나 폴백 경로를 씁니다. 엔진이 실제로 쓰는 쪽은 `engine.adapter().tracing`에 나옵니다. 디바이스를 열 때 정해지므로 엔진을 연 뒤에는 바꾸지 않습니다. 두 경로는 같은 이미지로 수렴하지만, 같은 시드에서도 비트까지 같지는 않습니다([아키텍처](02-architecture.md) §2.2).
- **한도를 넘는 요청은 `Error::Limit`입니다.** 기준 경로는 저장 버퍼 바인딩 하나(128 MiB)에 들어가는 만큼만 받습니다. 이미지는 8,388,608픽셀까지, 환경 이미지는 2,097,152픽셀까지, `max_bounces`는 64까지입니다. 메시 전체의 삼각형과 BVH 노드, 인스턴스도 각각 바인딩 하나에 들어가야 합니다. 큰 장면을 여러 바인딩으로 나누는 것([아키텍처](02-architecture.md) §2)은 아직 구현하지 않았습니다.
- **잘못된 값은 `Error::Invalid`입니다.** 인덱스가 범위를 벗어난 메시, 크기가 맞지 않는 법선이나 환경 이미지가 해당합니다. 없는 메시나 재질을 가리키는 인스턴스는 오류가 아니라 그려지지 않습니다.

## 4. 투과 (제안, 2026-12-01)

[OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/) v1.1.2의 반투명 기본층(translucent base)을 두 번에 나눠 넣습니다. 필드 이름, 기본값, 식은 사양과 그 기준 구현(`reference/open_pbr_surface.mtlx`)을 2026-12-01에 읽고 옮긴 것입니다. 구현하기 전에 적은 계약이고, 사용자가 승인한 것은 "투과를 효율보다 앞에 둔다"까지라서 아래 내용은 제안입니다.

**1차: 경계면과 흡수.** `OpenPbr`에 세 필드를 더합니다. 2026-12-01에 구현했고, 확인한 값은 [구현 계획](05-implementation-plan.md)의 "투과 1차"에 있습니다.

| 필드 | 기본값 | 뜻 |
|---|---|---|
| `transmission_weight` | `0.0` | 불투명 기본층(확산)과 반투명 기본층을 섞는 비율입니다. 0이면 지금과 같습니다. |
| `transmission_color` | `[1.0; 3]` | 매질을 지난 빛의 색입니다. |
| `transmission_depth` | `0.0` | 빛이 `transmission_color`만큼 남는 거리입니다. 0이면 거리와 상관없는 색조입니다. |

- **섞기**: 유전체 기본층은 `transmission_weight`로 불투명 기본층과 반투명 기본층을 섞은 것입니다. 금속성은 지금처럼 그 위에서 섞습니다. 금속에는 투과가 없습니다.
- **경계면**: 반사와 굴절이 같은 GGX 거칠기와 같은 굴절률을 씁니다. 굴절률은 지금처럼 `specular_weight`로 조정한 값입니다. `specular_weight`가 0이면 굴절률이 바깥과 같아져서 빛이 꺾이지 않고 지나갑니다. `specular_color`는 바깥에서 닿은 빛의 반사에만 곱합니다. 굴절과 안쪽에서의 반사에는 곱하지 않습니다.
- **깊이가 0보다 클 때**: 매질의 흡수 계수는 채널마다 `-ln(transmission_color) / transmission_depth`입니다. 경로가 매질 안에서 간 거리 `d`만큼 `exp(-계수 × d)`가 곱해집니다. 거리의 단위는 메시와 같은 장면 단위입니다. OpenPBR의 기본 단위는 cm이지만 `opale`의 장면에는 단위가 없습니다.
- **깊이가 0일 때**: 매질은 없고, 빛이 경계면을 굴절해 지날 때마다 `transmission_color`를 곱합니다. 닫힌 물체를 통과하면 들어갈 때와 나올 때 두 번 곱해집니다. 사양이 "비물리적인 색조"라고 적은 동작입니다.
- **안과 밖**: 삼각형의 앞면이 바깥입니다. 앞면은 꼭짓점 순서의 오른손 법선이 향하는 쪽입니다. 투과가 0인 재질은 지금처럼 양면이 같아서 꼭짓점 순서를 따지지 않습니다. 투과가 있는 재질에서만 순서가 뜻을 가집니다. 닫히지 않은 면은 뒷면 쪽 반공간 전체가 매질입니다. 바깥의 굴절률은 1입니다.
- **가중치가 0과 1 사이일 때**: 앞면에 닿은 경로는 `transmission_weight`의 확률로 반투명 기본층을, 나머지 확률로 불투명 기본층을 만납니다. 뒷면에 닿은 경로는 가중치와 상관없이 경계면만 만납니다. 매질 안에 있는 경로는 반투명 쪽으로 들어온 것이기 때문입니다.

넣지 않는 것과 그 이유입니다.

| 항목 | 이유 |
|---|---|
| 중첩된 유전체 | 경로는 매질 하나만 기억합니다. 물속의 유리처럼 매질 안에 다른 매질이 든 장면은 안쪽 물체를 나올 때 바깥 매질을 잊습니다. 겹친 물체의 우선순위 규칙이 필요해서 따로 정합니다. |
| 매질 안의 카메라 | 카메라 광선은 매질 밖에서 출발한다고 봅니다. 물속 시점은 중첩 유전체와 함께 정합니다. |
| 얇은 벽(`geometry_thin_walled`) | 불투명도(`geometry_opacity`)와 함께 넣습니다. |
| 분산(`transmission_dispersion_*`) | 스펙트럴 렌더링이 미정입니다([결정 기록](04-open-questions.md) #8). |
| 투명한 그림자 | 그림자 광선은 투과 재질을 포함한 모든 표면에서 막힙니다. 굴절을 거쳐 닿는 빛(코스틱, 물속에 든 햇빛)은 두 길로만 들어옵니다. 하나는 경계면 위의 점에서 고른 광원 쪽 방향을 굴절 로브로 평가하는 것이고, 다른 하나는 재질 샘플링이 광원에 닿는 것입니다. 첫째는 경계면이 거칠 때만 기여가 있어서, 매끈한 수면 아래의 빛은 잡음이 큽니다. 줄이는 기법은 효율 단계에서 다룹니다. |

**2차: 매질 안의 산란.** `transmission_scatter`와 `transmission_scatter_anisotropy`를 더합니다. 산란 계수는 `transmission_scatter / transmission_depth`이고, 흡수 계수는 소광 계수에서 산란 계수를 뺀 값입니다. 음수가 되는 채널이 있으면 가장 작은 값만큼 모든 채널을 올립니다(사양의 규칙). 위상 함수는 Henyey–Greenstein입니다. 깊은 물의 색은 여기서 나오고, 대기의 공기와 같은 장치를 씁니다([결정 기록](04-open-questions.md) #21). 2차의 계약은 1차를 구현한 뒤에 적습니다.
