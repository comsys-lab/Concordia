#ifndef CONCORDIA_EXT_H
#define CONCORDIA_EXT_H

/*
 * Concordia extensions for MQSim (flash-based tiered memory study).
 *
 * FTL modes (Device parameter <FTL_Mode>):
 *   VANILLA      : original MQSim behavior (DFTL-style CMT, no extra modeling).
 *   CONVENTIONAL : all mapping entries reside in SSD DRAM (no CMT miss), but
 *                  (1) every mapping update must be persisted to its flash
 *                      translation page (TP). Updates to the same TP that occur
 *                      while a TP program is in flight are coalesced into the
 *                      next TP program. Thus the number of TP programs depends on
 *                      how many distinct TPs the updated LPNs span
 *                      (contiguous vs non-contiguous LPNs).
 *                  (2) firmware FTL processing latency (lookup/update) is
 *                      modeled with FTL_Core_Count servers.
 *                  (3) optionally (Mapping_Update_On_Critical_Path) the write
 *                      buffer slot of a flushed page is released only after the
 *                      TP that persists its mapping is programmed.
 *                  Concordia trace flags (PPN-direct read, reservation,
 *                  pre-executed write, TRIM) are honored in this mode.
 *   IDEAL        : same as CONVENTIONAL, but translation and mapping updates
 *                  take zero time and no TP is ever written.
 *
 * Extended trace format (space separated):
 *   arrival_time device start_LBA size_in_sectors type [flags]
 *   type : 0 = WRITE, 1 = READ, 2 = TRIM (deallocate), 3 = RESERVE
 *   flags: READ  bit0      = PPN-direct read (bypass FTL translation)
 *          WRITE bits[1:0] = PPN_MODE (01 standard+return PPN, 10 reservation,
 *                            11 data write without mapping update)
 *          TRIM  bit0      = deferred release (mapping invalidation is persisted
 *                            together with the next reservation of the range)
 */

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include "../sim/Sim_Defs.h"
#include "SSD_Defs.h"
#include "NVM_Transaction.h"

namespace SSD_Components
{
	class NVM_Transaction_Flash;
	class NVM_Transaction_Flash_WR;
	class Address_Mapping_Unit_Page_Level;

	enum class Concordia_FTL_Mode { VANILLA, CONVENTIONAL, IDEAL };

	const uint32_t CONCORDIA_FLAG_READ_BYPASS = 0x1;
	const uint32_t CONCORDIA_FLAG_WRITE_MODE_MASK = 0x3;
	const uint32_t CONCORDIA_FLAG_WRITE_DATA_PREEXEC = 0x3;
	const uint32_t CONCORDIA_FLAG_TRIM_DEFERRED = 0x1;

	struct Concordia_Replay_Stat
	{
		sim_time_type First_arrival = INVALID_TIME;
		sim_time_type Last_arrival = 0;
		sim_time_type Last_completion = 0;
		uint64_t Completed_requests = 0;
		uint64_t Read_requests = 0, Write_requests = 0, Mgmt_requests = 0;
		uint64_t Read_bytes = 0, Write_bytes = 0;
		uint64_t Sum_read_device_time = 0, Sum_write_device_time = 0;   //Enqueue -> completion
		uint64_t Sum_read_delay = 0, Sum_write_delay = 0;               //Arrival -> completion
		sim_time_type First_read_arrival = INVALID_TIME, Last_read_completion = 0;
		sim_time_type First_write_arrival = INVALID_TIME, Last_write_completion = 0;
		//Busy time: total time during which at least one read (write) request of the replay is outstanding
		//(arrival -> completion). bytes / busy time is the throughput while the device is actually serving requests.
		uint64_t Outstanding_reads = 0, Outstanding_writes = 0;
		sim_time_type Read_busy_since = 0, Write_busy_since = 0;
		uint64_t Read_busy_time = 0, Write_busy_time = 0;
	};

	struct Concordia_Deferred_Write
	{
		stream_id_type Stream_id;
		LPA_type LPA;
		unsigned int Size_in_byte;
		data_timestamp_type DataTimeStamp;
		uint64_t Needed_gen;
	};

	class Concordia_Ext
	{
	public:
		//----- configuration (filled from the SSD config XML) -----
		static Concordia_FTL_Mode FTL_Mode;
		static sim_time_type FTL_Lookup_Latency;   //ns per translation
		static sim_time_type FTL_Update_Latency;   //ns per mapping update (per page, or per TP for reservations)
		static unsigned int FTL_Core_Count;
		static bool Mapping_Update_On_Critical_Path;
		static bool GC_Disabled;
		static unsigned int Mapping_Persist_Window; //max. pages that are programmed but wait for their mapping to be persisted (0 = DRAM buffer capacity)
		static unsigned int Destage_Depth_Per_Plane; //pages per plane that the write buffer may have in flight to the flash (MQSim default: 1)
		static bool Multiplane_Commands;           //false: one page command per die at a time (deterministic program throughput)
		static bool Lazy_Trim_Persist;             //TRIM invalidations are written back with the next update of the same TP
		//Host-side FTL (UTD / FlatFlash): the FTL work of this SSD is processed by host CPU threads that are shared with
		//the other SSDs of the host. The processing time of every FTL job is multiplied by this factor (1 = device FTL).
		static double FTL_Processing_Scale;
		//Coherence-aware page relocation (Section 3.5): a GC that relocates PPN-tracked pages synchronizes the host
		//twice (before the relocation: lock the PTEs; after it: update the PTEs and the CMD). The block is erased only
		//after both handshakes; ns per handshake, 0 = not modeled.
		static sim_time_type Tracked_GC_Sync_Latency;

		//----- helpers -----
		static bool Active() { return FTL_Mode != Concordia_FTL_Mode::VANILLA; }
		static bool Persist_enabled() { return FTL_Mode == Concordia_FTL_Mode::CONVENTIONAL; }
		static void Reset();
		static void Attach_mapping_unit(Address_Mapping_Unit_Page_Level* amu, unsigned int sectors_per_page, unsigned int entries_per_tp);
		static unsigned int Sectors_per_page() { return sectors_per_page; }

		//----- FTL firmware processing model -----
		//Returns the time at which the given transactions can be dispatched
		static sim_time_type Reserve_ftl_processing(const std::list<NVM_Transaction*>& transactions);
		static sim_time_type Occupy_ftl_cores(sim_time_type cost);

		//----- mapping persistence -----
		//Called after the mapping of a user write was updated. Returns the TP generation that must complete
		//before the write is durable (0 = nothing to wait for).
		static void On_user_write_mapped(NVM_Transaction_Flash_WR* tr);
		static bool On_gc_write_mapped(stream_id_type stream_id, LPA_type lpa);//true: the page is PPN-tracked
		static uint64_t Persist(stream_id_type stream_id, LPA_type lpa);
		static void Persist_translation_page(uint64_t stream_and_mvpn);//deferred persist of a reservation
		static void On_tp_write_done(stream_id_type stream_id, uint32_t mvpn);
		//Returns true if the completion of the write must be deferred (it is then queued internally)
		static bool Defer_write_completion(NVM_Transaction_Flash* tr);
		static void (*Deferred_write_completion_handler)(const Concordia_Deferred_Write&);

		//----- management commands -----
		static void Handle_reserve(stream_id_type stream_id, LPA_type start_lpa, LPA_type page_count);
		static void Handle_trim(stream_id_type stream_id, LPA_type start_lpa, LPA_type page_count, bool deferred);
		static bool Is_reserved(stream_id_type stream_id, LPA_type lpa);

		//----- statistics -----
		static void Count_serviced_transaction(NVM_Transaction_Flash* tr);
		static void Register_replay_stats(const std::string& output_path, std::vector<Concordia_Replay_Stat>* stats);
		static void Write_outputs();

		static uint64_t STAT_user_reads, STAT_user_writes, STAT_mapping_reads, STAT_mapping_writes;
		static uint64_t STAT_gc_reads, STAT_gc_writes, STAT_erases;
		static uint64_t STAT_bypass_reads, STAT_translated_reads, STAT_preexec_writes, STAT_conventional_writes;
		static uint64_t STAT_reserve_cmds, STAT_reserved_pages, STAT_reserve_tp_updates;
		static uint64_t STAT_trim_cmds, STAT_trimmed_pages, STAT_tp_persist_requests, STAT_tp_persist_coalesced;
		static uint64_t STAT_deferred_writes, STAT_tracked_gc_relocations, STAT_tracked_gc_sync_blocks;
		static uint64_t STAT_sum_ftl_wait_ns, STAT_ftl_jobs;
	private:
		struct TP_State
		{
			bool In_flight = false;
			bool Dirty_again = false;
			uint64_t Issued_gen = 0;
			uint64_t Completed_gen = 0;
			std::list<Concordia_Deferred_Write> Waiters;
		};
		static Address_Mapping_Unit_Page_Level* amu;
		static unsigned int sectors_per_page;
		static unsigned int entries_per_tp;
		static std::vector<sim_time_type> ftl_core_free_time;
		static std::unordered_map<uint64_t, TP_State> tp_states;
		static std::unordered_set<uint64_t> reserved_lpas;
		static std::unordered_set<uint64_t> tracked_lpas;
		static std::unordered_set<uint64_t> reserved_single_lpas;//reserved by a single-page reservation command
		static std::vector<std::pair<std::string, std::vector<Concordia_Replay_Stat>*>> replay_stats;
		static uint64_t key(stream_id_type s, uint64_t v) { return (((uint64_t)s) << 56) | v; }
		static void issue_tp_write(stream_id_type stream_id, uint32_t mvpn, TP_State& st);
	};
}

#endif // !CONCORDIA_EXT_H
